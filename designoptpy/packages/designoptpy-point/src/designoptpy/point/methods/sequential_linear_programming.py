# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Solve smooth constrained problems with steered l1 exact-penalty sequential linear programming.

The method accepts one continuous initial design, finite or outward infinite bounds, configured
constraints, and optional derivative and subproblem callbacks. It returns the last accepted
design, its objective and actual residuals, counts, and one record per iteration. Each iteration
linearizes the objective and the constraints and solves a linear program (LP) of the linearized
merit function inside a move box. It accepts the trial step when the actual merit decrease is
large enough compared with the predicted decrease. The ratio of the two decreases also adapts
the move limit. The default LP solver is the Python dense two-phase :func:`simplex`; a
caller-supplied ``linear_solver`` can replace it.

Algorithm
---------
The merit function is the objective plus the penalty weight nu times the l1 constraint violation::

    phi(x) = f(x) + nu * (sum(max(0, c(x))) + sum(abs(h(x))))

This is the l1 exact penalty function. Inequalities use ``c(x) <= 0``, equalities ``h(x) = 0``.

1. The method estimates the objective gradient g and the constraint Jacobians Jc and Jh inside
   the bounds.
2. The method builds the move box. Inside it, the method minimizes the linearized merit
   ``g @ d + nu * (sum(max(0, c + Jc @ d)) + sum(abs(h + Jh @ d)))``. Elastic variables
   ``t, u, v >= 0`` turn the absolute values into linear rows ``c + Jc @ d <= t`` and
   ``h + Jh @ d = u - v``. This elastic LP is always feasible, so an inconsistent linearization
   cannot stop the run. Each elastic variable also has an upper bound: twice the largest
   magnitude of its linearized residual in the move box. An optimum never needs more, so the
   bound keeps every optimum, and the simplex can certify an optimum with a finite movement
   limit on every column. A variable stays unbounded above when its bound, or its bound times
   its LP cost, overflows the float64 range, because the simplex scales a bounded column by its
   bound.
3. If the current design violates the constraints (an l1 violation above the constraint
   tolerance), the method steers the penalty weight. It multiplies nu by ten (at most ten times
   per subproblem) until the step removes the linearized violation, when a feasible linearization
   exists in the move box. Otherwise it multiplies until the step removes at least 0.1 of the
   largest possible reduction.
   The multiplication also continues until the predicted merit decrease is at least
   ``0.05 * nu`` times that violation reduction. A second LP without the objective gives the
   largest possible reduction. The method solves it only when a step keeps a linearized
   violation above the constraint tolerance, because a step that removes the violation passes
   the feasibility test for every largest possible reduction.
4. The predicted decrease is the decrease of the linearized merit. If it is zero within
   rounding, or the step is negligible, the design is stationary for the linear model. The
   method then takes a zero step and lets the stopping rule decide at the unchanged design.
5. Otherwise the method evaluates the trial. The ratio rho of actual to predicted merit decrease
   measures how well the linear model predicts the problem. The method accepts the trial when
   ``rho >= 0.1``. It divides the move limit by ``move_limit_update`` (up to ``move_limit``) when
   ``rho >= 0.75``, and multiplies it by that factor when ``rho < 0.25``.
6. After a rejected trial, the method solves the subproblem again in the smaller move box. When
   a rejected trial takes the move limit below ``minimum_move_limit``, the method compares the
   slope of the last subproblem with ``optimality_tolerance * max(1, first slope of the run)``.
   The slope is the predicted decrease divided by the largest step coordinate. A smaller slope
   means the design is stationary at the resolution of the move limit, and the method takes a
   zero step. Otherwise the run stops with NO_FEASIBLE_STEP at the last accepted design.
7. If an LP subproblem does not report an optimum, the run stops with NUMERICAL_ERROR at the
   last accepted design. The elastic LP is always feasible and bounded in its finite move box,
   so its failure, for example its pivot limit, is a failure of the step computation. It is not
   an SLP budget stop. ``SlpResult.subproblem_failure`` keeps the failed LP result with its own
   status.
8. The method applies the stopping rule. Convergence also requires feasibility of the original
   constraints. A zero step that does not converge would repeat at the same design, so the run
   stops. It stops with INFEASIBLE when the stopping rule passed at an infeasible design, and
   with NO_FEASIBLE_STEP otherwise.

When the evaluation budget denies a callback batch, the run stops with MAX_EVALUATIONS at the last
accepted design. A denied initial objective batch returns the initial design with a NaN objective
and no residuals. A denied initial constraint batch keeps the observed start objective with no
residuals and ``feasible=None`` (the budget-stop contract in
:mod:`designoptpy.point.methods.constrained`).

Infinite bounds. The elastic LP needs a finite step domain, so every move box must be finite. The
default relative move limits are finite for every design, so outward infinite bounds are allowed.
Absolute move limits scale by the design-box width, so a coordinate with an infinite width gives an
infinite move box, and the run raises ValueError.

Theory and limitations
----------------------
Linear models omit curvature. On a curved constraint, a trial step d violates the constraint by
about the curvature times ``norm(d)**2``. A move-limit policy that requires every trial to be
feasible can stall there. The merit function instead trades objective decrease against violation.
Intermediate designs can therefore be infeasible, and the method can restore feasibility from an
infeasible start. Feasibility is a reported outcome of the run, not a condition for accepting a
step.

For a weight nu larger than every constraint multiplier, a local minimizer of the constrained
problem is a local minimizer of phi. This makes the penalty exact. The steering rule raises nu
until the steps make linearized feasibility progress, so the weight does not need to be known in
advance (Byrd, Nocedal, and Waltz, 2008). A large weight makes the method favor feasibility and
can slow objective progress; nu never decreases in a run.

Shrinking move limits resolve curvature near a solution, at the cost of more trials. The ratio
test needs one model evaluation per trial; the steering LPs need no model evaluation. Dense
simplex tableaus suit small or moderate subproblems. The elastic variables add one column per
inequality and two per equality, and their finite upper bounds add one tableau row each. Move
limits are dimensionless: relative limits scale by ``max(abs(x_i), 1)``, absolute limits by the
design-box width.

Objective stagnation at a feasible design triggers the default final stationarity check (see
:class:`StationarityOptions`). The result remains a local calculation that depends on model
smoothness and derivative accuracy (Fletcher and Sainz de la Maza, 1989).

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

Here, feasible means that the configured optimization constraints are satisfied.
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
    """Configure steered l1 exact-penalty sequential linear programming (SLP).

    The defaults are 100 iterations, objective tolerance 1e-6, move_limit=0.5,
    move_limit_update=0.5, minimum_move_limit=1e-6, initial_penalty_weight=1, and
    optimality_tolerance=1e-6. Each elastic linear program (LP) uses the Python dense simplex,
    ``SimplexOptions(tolerance=1e-6)``. StationarityOptions enables the final linearized
    feasible-descent verification by default.

    The move limit bounds the step of each subproblem, where the linear model is trusted. The
    ratio test adapts it: a poor trial shrinks it and a very good trial enlarges it. The penalty
    weight converts constraint violation into objective units in the merit function.

    Attributes
    ----------
    derivative_policy : DerivativePolicy
        Finite-difference steps, step mode, stencils, and row cap of the numerical gradients,
        Jacobians, and Hessians inside bounds; see :class:`~designoptpy.point.DerivativePolicy`.
        The final verification keeps the nominal three-point stencil. Supplied analytic
        providers also serve final verification.
    reuse_final_derivatives : bool
        True (default) lets the final stationarity check reuse the objective gradient and the
        constraint Jacobians of the last iteration when the run ends at exactly that design,
        for example after a zero step. The check then makes no derivative rows; the verdict is
        the same for a deterministic model, because the function, the design, the steps, and
        the base values are the same. Under an evaluation budget, a check that a new estimate
        would exceed can then complete. The reuse assumes a deterministic model: set False for
        a model that can change between calls, so the check always estimates new derivatives.
        The reuse applies only with the three-point ``first_derivative_stencil`` and without
        ``gradient_relative_points`` and ``jacobian_relative_points`` (both None), the nominal
        stencils of the check.
    stationarity : StationarityOptions
        Controls for final verification, active inequalities, and feasible-descent
        linear programs. Verification is enabled by default.
    retain_derivative_records : bool
        False (default) keeps no finite-difference record. True stores in each iteration record
        the :class:`~designoptpy.core.numdiff.DerivativeResult` of the objective gradient
        (``gradient_record``) and of the stacked constraint Jacobian
        (``constraint_jacobian_record``) that the iteration computed by finite differences.
        A record holds the evaluated probe designs, their values, the stencil offsets, the
        requested steps, and the row count. It is None for an analytic callback. The switch is
        independent of history thinning and of the final stationarity check, which keeps no
        record. Tradeoff: a gradient or Jacobian record holds about ``2 n`` rows of ``n``
        coordinates per iteration; iterates, counts, and statuses do not change.
    history_stride : int
        The history retains the first and latest completed iterations, and every history_stride
        iterations. A positive integer.
    history_limit : int | None
        None or a nonnegative cap on retained records; ``0`` keeps no record. The history keeps
        the latest selected records. Retention does not change counts or completed iterations,
        and ``stop_callback`` still sees every completed record.
    retain_evaluations : bool
        True (default) stores in each record's ``evaluation`` the :class:`ObjectiveEvaluation`
        of its point: the raw objective columns and the scalarized objective. It comes from the
        objective call that produced ``objective_value``, so it costs no extra row. False
        stores None.
    retain_derivatives : bool
        True (default) stores in each record's ``linearization`` the objective gradient and the
        constraint Jacobians of the iteration, taken at the design before the iteration. One
        record then keeps about ``n + n * (m + p)`` more numbers for n variables, m inequality
        residuals, and p equality residuals. False stores None, and the default elastic LPs keep
        their pivot records without tableaus (``retain_tableau=False``). A supplied
        ``linear_solver`` is not changed. The finite-difference records follow the separate
        switch ``retain_derivative_records``.
    max_iterations : int
        Maximum number of linearizations. Rejected trials inside one iteration do not count.
        A nonnegative integer; zero evaluates and classifies the initial design.
    tolerance : float
        Finite nonnegative absolute objective-change tolerance of the default stopping rule.
    objective_relative_tolerance : float
        Finite nonnegative relative partner of ``tolerance``, default 0. The default rule stops
        when the objective change is at most
        ``tolerance + objective_relative_tolerance * max(|f_previous|, |f_current|)``
        (:func:`~designoptpy.point.objective_change_within_tolerance`). Zero keeps the
        absolute rule bit for bit. A custom ``convergence_function`` receives only ``tolerance``.
    move_limit : float
        Positive finite initial and largest move limit parameter, dimensionless. Relative mode
        allows ``move_limit * max(abs(x_i), 1)`` per coordinate; absolute mode allows
        ``move_limit * (upper_i - lower_i)``. Both modes clip the move box to the design box.
    move_limit_update : float
        Move limit factor in the open interval (0, 1), default 0.5. A poor trial
        (``rho < 0.25``) multiplies the move limit by it; a very good trial (``rho >= 0.75``)
        divides the move limit by it, up to ``move_limit``.
    minimum_move_limit : float
        Positive finite smallest move limit parameter, default 1e-6. A rejected trial below it
        ends the inner trial loop with the slope test of ``optimality_tolerance``.
    initial_penalty_weight : float
        Positive finite initial merit weight nu, default 1, in objective units per residual unit.
        Steering multiplies it by ten when needed; it never decreases.
    optimality_tolerance : float
        Positive finite relative slope tolerance at a collapsed move limit, default 1e-6.
    simplex_options : SimplexOptions
        Pivot budget, tolerance, and pivot rule of each elastic LP, default
        ``SimplexOptions(tolerance=1e-6)``.
    stop_callback : StopCallback | None
        Optional callback called after each iteration. A true return value requests termination.
    """

    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)
    reuse_final_derivatives: bool = True
    stationarity: StationarityOptions = field(default_factory=StationarityOptions)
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
        """Validate move limits, merit controls, and the supplied solver policies.

        The method requires positive finite move limits, a move factor in (0, 1), a positive
        finite penalty weight and slope tolerance, and the documented policy types.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`SlpOptions`.

        Returns
        -------
        None
            The method validates and initializes this SlpOptions instance in place. It returns no
            value.

        Raises
        ------
        TypeError
            If counts, policy objects, or stop_callback have invalid types.
        ValueError
            If counts, tolerances, move controls, or the penalty weight violate their limits.
        """
        _normalize_real_fields(self)
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy")
        for name in ("reuse_final_derivatives", "retain_derivative_records"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        if not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions")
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
    """Record one sequential linear programming (SLP) iteration.

    ``point``, ``objective_value``, and ``constraints`` describe the design after the iteration:
    the accepted trial, or the unchanged design after a zero step. The merit fields use the penalty
    weight of the iteration after steering.

    Attributes
    ----------
    move_limit : float
        Move limit parameter after the ratio-test updates of this iteration.
    penalty_weight : float
        Merit penalty weight nu after steering.
    merit_value : float
        Merit ``f + nu * violation`` at ``point``.
    predicted_merit_reduction : float
        Decrease of the linearized merit from the last subproblem, in objective units.
    actual_merit_reduction : float
        Measured merit decrease of the accepted trial; zero after a zero step.
    rejected_trials : int
        Number of evaluated trials that the ratio test rejected in this iteration.
    step : FloatArray
        Applied design change, shape (n_variables,); zero after a zero step.
    subproblem_result : OptimizationResult
        Result of the last elastic LP. Its point holds the step followed by the elastic variables
        ``t``, ``u``, and ``v``.
    gradient_record : DerivativeResult | None
        Finite-difference record of the objective gradient at the start of the iteration, kept
        with ``retain_derivative_records=True``; None (default) otherwise and for
        ``gradient_function``. Its ``values[0, 0]`` is the gradient.
    constraint_jacobian_record : DerivativeResult | None
        Finite-difference record of the stacked constraint Jacobian at the start of the
        iteration, kept with ``retain_derivative_records=True``; None (default) otherwise, for
        ``jacobian_function``, and without constraint residuals. Its ``values[0]`` holds the
        inequality rows followed by the equality rows, and ``function_values`` holds the
        inequality residuals followed by the equality residuals of each evaluated design.
    linearization : ConstraintLinearization | None
        Objective gradient and constraint Jacobians of this iteration, taken at the design
        before the iteration (``linearization.point``). None when
        ``SlpOptions.retain_derivatives`` is False.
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
    """Constrained result with the subproblem-failure evidence of SLP.

    Attributes
    ----------
    subproblem_failure : OptimizationResult | None
        Result of the elastic LP that failed and stopped the run, with its own status and
        message; None when no subproblem failed. The run status is then NUMERICAL_ERROR.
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

    The method needs one continuous initial design and finite or outward infinite bounds. In each
    iteration, it linearizes the objective and the constraints, solves the elastic linear program
    (LP) of the linearized merit function in a move box, and steers the penalty weight at an
    infeasible design. It accepts the trial when the ratio of actual to predicted merit decrease
    is at least 0.1. A rejected trial shrinks the move box and solves the subproblem again.
    Intermediate designs can be infeasible. The method returns the last accepted design with its
    objective and actual residuals, counts, and one :class:`SlpIteration` per iteration. The
    module docstring lists the algorithm steps and the theory.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem containing the objective, constraints, bounds, and initial design. Outward
        infinite bounds are allowed when every move box is finite: the default relative move
        limits are; absolute move limits need finite widths.
    options : SlpOptions | None
        Move limits, merit controls, simplex settings, stopping tolerance, and iteration limit. If
        omitted, the method uses :class:`SlpOptions` defaults.
    relative_move_limit : bool
        True (default) uses :func:`relative_move_limits`, which scales the move limit by
        ``max(abs(x), 1)``. False uses :func:`absolute_move_limits`, which scales it by the
        design-box width, so it needs finite bounds. Ignored when ``move_limit_function`` is
        supplied.
    move_limit_function : MoveLimitFunction | None
        Custom callback ``(point, move_limit, lower, upper) -> Bounds``. The solver passes copies
        of the current design and of the design bounds and the current move limit parameter. It
        calls the callback again with a smaller move limit after a rejected trial. The callback
        returns finite ordered bounds inside the design bounds; otherwise the method raises
        ValueError.
    gradient_function : GradientFunction | None
        Optional ``(scalar, copied_point) -> gradient`` callback for the
        supplied scalar objective. The callback returns one finite real component per variable;
        the method flattens the result to shape ``(n_variables,)``.
        If omitted, the method uses bound-aware finite differences under derivative_policy.
    jacobian_function : JacobianFunction | None
        Optional ``(problem, copied_point) -> (inequality, equality)`` callback.
        The callback returns finite real Jacobian matrices with one residual per row and
        one variable per column. An absent family has shape ``(0, n_variables)``.
        If omitted, the method uses bound-aware finite differences under derivative_policy.
    linear_solver : LinearSubproblemSolver | None
        Optional ``(linear_program) -> OptimizationResult`` callback for each elastic LP, also
        for the steering LPs. The program has the variables ``[d, t, u, v]``: the step d in
        displacement coordinates, then the elastic variables. The move box bounds d. Each
        elastic variable has an upper bound that keeps every optimum (twice the largest
        magnitude of its linearized residual in the move box), or ``inf`` when that bound or
        the bound times the LP cost of the variable overflows. A successful result holds them
        in this order in ``point``. An unsuccessful result stops the run with
        NUMERICAL_ERROR; ``subproblem_failure`` retains its original status and message. If
        omitted, use :func:`simplex` with ``options.simplex_options``.
    convergence_function : ConvergenceFunction | None
        Optional ``(state) -> bool`` stop rule that replaces the objective-change rule.
        ``state`` is a :class:`~designoptpy.point.ConvergenceState` with the iteration (from
        one), the accepted design ``point`` and the design ``starting_point`` before the
        iteration (equal after a zero step), their evaluator scalars, ``tolerance`` of the
        options, and the one-row residuals at ``point`` in ``constraints``. A true decision at a
        feasible design triggers final verification.

    Returns
    -------
    SlpResult
        Final design, objective, constraint residuals, status, evaluation counts, and the
        retained :class:`SlpIteration` records. ``counts.subproblems`` counts every solved LP,
        including steering LPs; the violation-only LP of a trial is solved only when a step keeps
        a linearized violation above the constraint tolerance. The status is CONVERGED when the
        stopping rule and feasibility hold and the final stationarity check passes. It is
        STALLED when that check fails. NO_FEASIBLE_STEP means no descent at the smallest move
        limit, or a non-converging zero step. INFEASIBLE
        means that the stopping rule passed at an infeasible design. NUMERICAL_ERROR means that an
        LP subproblem failed; its result is in ``subproblem_failure``. The other statuses are
        STOPPED and MAX_ITERATIONS. MAX_EVALUATIONS means that the evaluation budget denied a
        batch, also one of the stationarity check. A budget stop keeps the last accepted
        design. A denied initial
        objective batch gives the initial design, a NaN objective, and
        ``final_constraints=None``; a denied initial constraint batch keeps the observed start
        objective with ``final_constraints=None`` and ``feasible=None``.

    Raises
    ------
    ValueError
        A move box is not finite, ordered, and inside the design bounds (for example absolute
        move limits with an infinite bound), or a linear solver returns a point with another
        shape or with nonfinite values.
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
        """Count and solve one elastic LP with the configured solver.

        Parameters
        ----------
        program : LinearProgram
            Elastic linear program including artificial variables that measure constraint
            relaxation.

        Returns
        -------
        OptimizationResult
            Result from the injected solver or simplex solver. The subproblem count increases once,
            and the solver's termination status is preserved.
        """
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
    """Hold the linearization of the objective and the constraints at the current design.

    Attributes
    ----------
    objective : float
        Objective value f at the design.
    gradient : FloatArray
        Objective gradient g, shape (n_variables,).
    inequality, equality : FloatArray
        Residuals c and h, shapes (n_inequalities,) and (n_equalities,).
    inequality_jacobian, equality_jacobian : FloatArray
        Jacobians Jc and Jh with one residual per row.
    """

    objective: float
    gradient: FloatArray
    inequality: FloatArray
    inequality_jacobian: FloatArray
    equality: FloatArray
    equality_jacobian: FloatArray


@dataclass(frozen=True, slots=True)
class _MeritStep:
    """Hold the step of one merit subproblem and its prediction.

    Attributes
    ----------
    step : FloatArray | None
        Step d, shape (n_variables,), or None after a failed LP.
    penalty_weight : float
        Steered penalty weight, at least the input weight.
    reduction : float
        Predicted merit decrease ``nu * v0 - (g @ d + nu * v(d))``, with the l1 violation v.
    scale : float
        Magnitude of the summed prediction terms, for the rounding test of a zero decrease.
    result : OptimizationResult
        Result of the last merit LP, or of the failed LP.
    """

    step: FloatArray | None
    penalty_weight: float
    reduction: float
    scale: float
    result: OptimizationResult


def _violation(inequality: FloatArray, equality: FloatArray) -> float:
    """Return the l1 violation ``sum(max(0, c)) + sum(abs(h))``; empty families give zero.

    Parameters
    ----------
    inequality : FloatArray
        Real inequality residual vector. Nonpositive entries are satisfied.
    equality : FloatArray
        Real equality residual vector. Zero entries are satisfied.

    Returns
    -------
    float
        Nonnegative sum of positive inequality residuals and equality magnitudes. Empty residual
        families contribute zero.
    """
    return float(np.sum(np.maximum(inequality, 0.0)) + np.sum(np.abs(equality)))


def _linearized_violation(model: _LinearModel, step: FloatArray) -> float:
    """Return the l1 violation of the linearized constraints ``c + Jc @ d`` and ``h + Jh @ d``.

    Parameters
    ----------
    model : _LinearModel
        Current residual vectors and Jacobians, one Jacobian row per constraint.
    step : FloatArray
        Design displacement vector with shape (n_variables,).

    Returns
    -------
    float
        Nonnegative sum of linearized residual violations. This local approximation does not certify
        nonlinear feasibility.
    """
    return _violation(
        model.inequality + model.inequality_jacobian @ step,
        model.equality + model.equality_jacobian @ step,
    )


def _elastic_program(model: _LinearModel, step_bounds: Bounds, weight: float) -> LinearProgram:
    """Return the elastic LP of the linearized merit function in a move box.

    The program minimizes ``g @ d + w * (sum(t) + sum(u) + sum(v))`` subject to
    ``c + Jc @ d <= t``, ``h + Jh @ d = u - v``, ``t, u, v >= 0``, the elastic upper bounds
    below, and the move box. With ``w = inf``, it minimizes the violation
    ``sum(t) + sum(u) + sum(v)`` alone. The elastic variables can always absorb the
    linearized violation, so the program is feasible. The finite move box bounds d, and the
    positive elastic costs bound t, u, and v, so the program has a finite optimum.

    Each elastic variable of the residual row ``r(d) = c_i + J_i @ d`` (or ``h_i + J_i @ d``)
    has the upper bound ``2 * (|c_i| + |J_i| @ max(|lower|, |upper|))``, with the move box
    ``[lower, upper]``. The sum in parentheses bounds ``|r(d)|`` for every d in the box, and the
    factor two leaves room for the rounding of that sum. The elastic costs are positive, so an
    optimum sets ``t_i = max(0, r(d))``, ``u_i = max(0, r(d))``, and ``v_i = max(0, -r(d))``.
    These values are inside the bounds, so the bounds keep every optimum of the program.
    A variable stays unbounded above when its bound, or its bound times its cost (``w``, or 1
    for ``w = inf``), overflows the float64 range.

    Theory: the bounds give each column of the dense simplex a finite movement limit. Its dual
    certificate bounds the gain of a column by the residual cost times that limit. Without a
    limit, a residual cost slightly below zero from rounding makes the dual bound minus infinity.
    An objective slope just above the penalty weight gives such a residual cost on an elastic
    column, and the simplex then reports NUMERICAL_ERROR for an optimal tableau. The simplex
    also scales each bounded column by its bound width, so the scaled cost of an elastic column
    is its cost times its bound. An overflowing scaled cost would stop the simplex with
    ValueError, so such a variable keeps no bound and the simplex solves it as an unbounded
    column.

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
        Program in the variables ``[d, t, u, v]`` with constant zero.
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
        A successful result holds a point with another length or with nonfinite values.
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
    """Minimize the linearized l1 merit function in a move box and steer its weight.

    The function solves the elastic LP for the penalty weight. If the current design is
    infeasible, it multiplies the weight by ten, at most ten times, until the step removes the
    linearized violation when a feasible linearization exists in the move box (or removes at
    least 0.1 of the largest possible reduction otherwise). The multiplication also continues
    until the predicted merit decrease is at least ``0.05 * nu`` times that violation reduction.
    This is the steering rule of Byrd, Nocedal, and Waltz (2008). The LP of the violation alone
    gives the largest possible linearized violation reduction.

    The function solves the violation-only LP lazily: only in the first steering pass whose step
    keeps a linearized violation above ``constraint_tolerance``, and then keeps its value. A step
    with linearized violation ``v`` at most that tolerance passes the feasibility test for every
    largest possible reduction. Here ``v0`` is the violation of the current design and
    ``v_best`` that of the violation-only step. If ``v_best <= tolerance``, the test asks for
    ``v <= tolerance``. Otherwise ``v <= tolerance < v_best``, so the step reduction ``v0 - v``
    exceeds ``v0 - v_best`` and therefore 0.1 of it; it is also positive, because
    ``v0 > tolerance``. Rounding keeps these inequalities. The steps, weights, and iterates are
    therefore the same as with an eager solve. Only the LP count is smaller, and a failure of an
    LP whose result would not be used cannot stop the run.

    Parameters
    ----------
    model : _LinearModel
        Linearization at the current design.
    step_bounds : Bounds
        Finite move box in step coordinates.
    penalty_weight : float
        Current positive finite penalty weight.
    steer : bool
        True when the l1 violation of the current design exceeds ``constraint_tolerance``; only
        then is the weight steered.
    constraint_tolerance : float
        Nonnegative tolerance below which a linearized violation counts as removed.
    solve : Callable[[LinearProgram], OptimizationResult]
        Counting LP solver.

    Returns
    -------
    _MeritStep
        Step, steered weight, predicted merit decrease and its rounding scale, and the last LP
        result. ``step`` is None when an LP reports no optimum.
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
    """Return the validated move box of the current move limit.

    The function uses ``move_limit_function`` when supplied, otherwise
    :func:`relative_move_limits` or :func:`absolute_move_limits`. The box must be finite, ordered,
    and inside the design bounds, because the elastic LP needs a finite step domain.

    Parameters
    ----------
    point : FloatArray
        Current design, shape (n_variables,).
    move_limit : float
        Current positive move limit parameter.
    bounds : Bounds
        Design bounds.
    relative : bool
        True selects the relative helper when no callback is supplied.
    move_limit_function : MoveLimitFunction | None
        Custom move box callback.

    Returns
    -------
    Bounds
        Move box in design coordinates.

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
    """Return move bounds of a fixed fraction of the design-box width, inside the design box.

    The function uses the coordinate distance ``move_limit * (upper - lower)`` on each side of
    point, then intersects the box with the design bounds. The distance does not depend on the
    current design: "absolute" means a fixed fraction of the design-box width. The parameter is
    dimensionless, so each coordinate moves in proportion to its own design interval.

    Parameters
    ----------
    point : array_like
        Current design, shape (n_variables,), the center of the move bounds.
    move_limit : FloatArray | float
        Nonnegative dimensionless fraction of the design-box width, scalar or one value per
        variable. A negative value crosses the bounds and raises ValueError.
    lower : array_like
        Per-variable lower bounds.
    upper : array_like
        Per-variable upper bounds. An infinite width gives an infinite distance and an infinite
        move bound, which the SLP move-box check rejects.

    Returns
    -------
    Bounds
        Lower and upper move bounds, clipped to the design bounds.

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
    """Return move bounds relative to the coordinate magnitude, inside the design box.

    The function uses the coordinate distance ``move_limit * max(abs(point), 1)`` on each side of
    point, then intersects the box with the design bounds. The minimum scale of one gives zero and
    small coordinates a nonzero move distance. The parameter is dimensionless; the distance
    follows the current coordinate magnitude, not the design-box width.

    Parameters
    ----------
    point : array_like
        Current design, shape (n_variables,), the center of the move bounds.
    move_limit : FloatArray | float
        Nonnegative dimensionless relative move limit, scalar or one value per variable. A
        negative value crosses the bounds and raises ValueError.
    lower : array_like
        Per-variable lower bounds.
    upper : array_like
        Per-variable upper bounds.

    Returns
    -------
    Bounds
        Lower and upper move bounds, clipped to the design bounds.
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
