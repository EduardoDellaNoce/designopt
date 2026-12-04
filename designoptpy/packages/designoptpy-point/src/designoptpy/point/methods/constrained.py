# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Shared derivative, stopping, and verification tools of the constrained local methods.

Sequential linear programming (SLP), sequential quadratic programming (SQP), the method of moving
asymptotes (MMA), and the penalty and barrier methods use these tools. The public parts are
:class:`StationarityOptions` and :func:`verify_constrained_stationarity`.

The module docstring of :mod:`designoptpy.point.problem` defines feasible. The residuals come
from every constraint source of the problem through ``OptimizationProblem.evaluate_constraints``:
the linear rows first, then the nonlinear callbacks.

Derivatives
-----------
An analytic callback replaces the finite differences when it is supplied. The numerical gradient
and Jacobians use the objective value and the residuals that the solver already holds at the
design as their stencil base values. A derivative therefore evaluates only its probe designs, and
every probe stays inside the bounds.

Stationarity check
------------------
A small objective change between iterations is a stop rule, not evidence of a minimum. When the
stop rule passes at a feasible design, the methods test first-order stationarity at that design:
does a direction remain that lowers the objective and keeps the linearized constraints?

The linearized feasible cone holds the directions d that keep each active inequality, every
equality, and each active bound. A linear program (LP) finds the steepest first-order descent
direction in this cone, within the 1-norm ball of radius r::

    minimize    g @ d
    subject to  J_c[active] @ d <= 0,  J_h @ d == 0,  norm(d, 1) <= r,
                d_i >= 0 at an active lower bound,  d_i <= 0 at an active upper bound.

Here g is the objective gradient and J_c and J_h are the inequality and equality Jacobians. A
fixed coordinate (equal bounds) is active at both bounds, so ``d_i = 0``. The LP uses the split
``d = p - q`` with ``p, q >= 0`` and ``sum(p) + sum(q) <= r``, which is the LP form of the 1-norm
ball. It drops ``p_i`` at an active upper bound and ``q_i`` at an active lower bound. The dense
:func:`simplex` solves it. The measure is the descent rate ``max(0, -(g @ d)) / r``. The design is
stationary when the LP ends OPTIMAL and the measure is at most the threshold ``tolerance * scale``.
The solvers use ``scale = max(1, ||pg_0||_inf)``, with the projected gradient pg_0 at the initial
design: the stationarity scale of the line-search methods.

Theory. By Farkas' lemma, ``g @ d >= 0`` on the linearized feasible cone is the Karush-Kuhn-Tucker
(KKT) stationarity condition with nonnegative inequality multipliers. The 1-norm ball is the dual
of the infinity norm. When the cone has only bound restrictions, the LP value is therefore
``-r * ||pg||_inf`` for the projected gradient pg, and the check equals the projected-gradient
test of the gradient methods. Inactive bounds do not limit d, so a short distance to an inactive
bound cannot hide a large gradient: minimizing ``-x`` on ``[0, 1e-8]`` fails at every design below
the upper bound.

Activity. An inequality is active when its residual is close to zero. A bound is active when the
distance to it is small relative to the finite width of its coordinate. The relative distance
keeps a narrow box free, and it accepts a design that an interior-point subproblem (MMA) keeps a
small distance inside a bound. A barrier design lies a distance ``mu / lambda`` inside an active
inequality, with the barrier factor mu and the multiplier lambda. That distance can exceed the
activity tolerance. With multiplier estimates, an inequality is therefore also active when
``lambda_i * max_j |J_c[i, j]|`` exceeds the threshold. Without this rule, the LP could move
toward that inequality and report about that rate as descent.

Limits. The check is tolerance-limited first-order evidence at one design. It depends on the
derivative accuracy and on constraint regularity: the local constraint derivatives must represent
the feasible directions. It does not prove a local minimum. When the check fails, a CONVERGED
claim becomes STALLED.

Budget stops
------------
When the evaluation budget denies a callback batch, a constrained method returns MAX_EVALUATIONS
instead of raising ``EvaluationBudgetExceededError``. The initial evaluation has two batches: the
objective, then the constraints.

- A denied objective batch leaves no evaluated design. The result holds the initial design with
  a NaN objective.
- When only the constraint batch is denied, SLP, SQP, and MMA keep the observed start objective,
  with ``feasible=None``. The budget charged that objective row, so NaN would discard true evidence.
  ``ConstrainedOptimizationResult.final_constraints`` states the residuals of both cases. The
  penalty and augmented-Lagrangian methods return a NaN objective for a denial in either batch.
- A later denial keeps the last accepted design with its objective, residuals, history, and
  counts. A denial inside the stationarity check changes a CONVERGED claim to MAX_EVALUATIONS,
  because an unverified claim is not convergence evidence.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.core.validation import validate_integer
from designoptpy.point.differentiation import (
    DerivativePolicy,
    FirstDerivativeStencil,
    _general_stencil_derivative,
    _jacobian_sweep,
    _sweep_callback,
)
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.methods._gradient import (
    GradientFunction,
    _gradient,
    _projected_gradient,
    _single_initial_point,
    objective_change_within_tolerance,
)
from designoptpy.point.methods.simplex import SimplexOptions, simplex
from designoptpy.point.problem import (
    Bounds,
    ConstraintValues,
    ObjectiveFunction,
    OptimizationProblem,
    PenalizedObjectiveValues,
    _as_real_scalar,
)
from designoptpy.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    ConstraintLinearization,
    ConvergenceFunction,
    ConvergenceState,
    EvaluationBudgetExceededError,
    EvaluationCounts,
    ObjectiveEvaluation,
    OptimizationStatus,
    StationarityEvidence,
)

JacobianFunction = Callable[[OptimizationProblem, FloatArray], tuple[FloatArray, FloatArray]]


ConstraintEvaluator = Callable[[ArrayLike], ConstraintValues]
"""Function ``(points) -> ConstraintValues`` that evaluates every constraint source of a problem.
"""


@dataclass(frozen=True, slots=True, eq=False)
class StationarityOptions(ImmutableArrayRecord):
    """Options of the final first-order stationarity check of the constrained local methods.

    The module docstring explains the check. The solvers run it when their stop rule passes at a
    feasible design, and :func:`verify_constrained_stationarity` runs it on one design.

    Attributes
    ----------
    verify : bool, default=True
        True runs the check. False keeps a CONVERGED claim without it.
    tolerance : float | None, default=None
        Largest accepted descent rate relative to the scale ``max(1, ||pg_0||_inf)``, finite and
        at least 0. None uses ``max(sqrt(constraint_tolerance), 1e-6)``, which is 1e-3 for the
        default constraint tolerance 1e-6. The square root follows from the stop rule: near a
        minimizer, an objective change of about t corresponds to a first-order descent rate of
        about ``sqrt(t)``.
        Tradeoff: ``tolerance=1e-6`` gives the strictness of the gradient-method default, but slowly
        converging methods, such as SLP on a curved constraint, then often report STALLED.
    active_set_tolerance : float | None, default=None
        Activity threshold, finite and at least 0. An inequality with residual at least
        ``-active_set_tolerance`` is active. A bound is active within ``active_set_tolerance``
        times the finite positive width of its coordinate (one for an infinite width). None uses
        ``max(constraint_tolerance, 1e-8)``.
    radius : float, default=1.0
        Radius of the 1-norm ball of trial directions, finite and positive. The LP value grows in
        proportion to it and the measure divides by it, so the verdict does not depend on it
        except through rounding.
    simplex_max_iterations : int, default=100
        Pivot budget of the verification LP, at least 0. An LP that ends before an optimum fails
        the check.
    simplex_tolerance : float, default=1e-10
        Certificate and materiality tolerance of the verification LP, finite and positive; see
        :class:`SimplexOptions`.
    simplex_pivot_rule : {'dantzig', 'bland'}, default="dantzig"
        Pivot rule of the verification LP; see :class:`SimplexOptions`.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain.
    """

    verify: bool = True
    tolerance: float | None = None
    active_set_tolerance: float | None = None
    radius: float = 1.0
    simplex_max_iterations: int = 100
    simplex_tolerance: float = 1e-10
    simplex_pivot_rule: Literal["dantzig", "bland"] = "dantzig"

    def __post_init__(self) -> None:
        """Validate and normalize the fields; the class docstring states their domains."""
        if not isinstance(self.verify, bool):
            raise TypeError("verify must be boolean")
        for name in ("tolerance", "active_set_tolerance", "radius"):
            value = getattr(self, name)
            if value is None and name != "radius":
                continue
            value = _as_real_scalar(value, name=name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, value)
        if self.radius <= 0.0:
            raise ValueError("radius must be positive")
        object.__setattr__(
            self,
            "simplex_max_iterations",
            validate_integer(self.simplex_max_iterations, "simplex_max_iterations", minimum=0),
        )
        simplex_tolerance = _as_real_scalar(self.simplex_tolerance, name="simplex_tolerance")
        if not np.isfinite(simplex_tolerance) or simplex_tolerance <= 0.0:
            raise ValueError("simplex_tolerance must be finite and positive")
        object.__setattr__(self, "simplex_tolerance", simplex_tolerance)
        if not isinstance(self.simplex_pivot_rule, str):
            raise TypeError("simplex_pivot_rule must be 'dantzig' or 'bland'")
        object.__setattr__(
            self,
            "simplex_pivot_rule",
            parse_choice(self.simplex_pivot_rule, ("dantzig", "bland"), name="simplex_pivot_rule"),
        )
        ImmutableArrayRecord.__post_init__(self)


def _constraint_jacobians(
    problem: OptimizationProblem,
    point: FloatArray,
    values: ConstraintValues,
    policy: DerivativePolicy | None = None,
    stencil: FirstDerivativeStencil = "three-point",
    *,
    relative_points: tuple[int, ...] | None = None,
    retain_record: bool = False,
) -> tuple[FloatArray, FloatArray, DerivativeResult | None]:
    """Estimate the inequality and equality Jacobians at one design in one stencil sweep.

    Each probe design evaluates the constraints once. The sweep stacks the inequality residuals
    above the equality residuals and splits the rows of the stacked Jacobian afterward.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with at least one constraint source.
    point : FloatArray
        Design inside the bounds, shape (n_variables,).
    values : ConstraintValues
        One-row residuals at ``point``, the base value of the stencil.
    policy : DerivativePolicy | None
        Steps, step mode, ``typical_x``, and row cap; None uses the defaults.
    stencil : {"three-point", "two-point"}
        Nominal stencil, used when ``relative_points`` is None.
    relative_points : tuple[int, ...] | None
        Offsets of a general stencil (see :func:`designoptpy.core.numdiff.gradient`), or None.
    retain_record : bool
        True also returns the finite-difference record of the sweep.

    Returns
    -------
    inequality : FloatArray
        Shape (n_inequalities, n_variables).
    equality : FloatArray
        Shape (n_equalities, n_variables).
    record : DerivativeResult | None
        Record of the stacked sweep with ``retain_record``: ``values[0]`` is the stacked Jacobian,
        and ``function_values`` holds the inequality residuals followed by the equality residuals
        of each evaluated design. None otherwise. Without residuals, no probe is evaluated and the
        record is None.
    """
    constraints = _required_constraints(problem)
    inequality_count = values.inequality.shape[1]
    if inequality_count + values.equality.shape[1] == 0:
        return np.empty((0, point.size)), np.empty((0, point.size)), None

    def stacked(residuals: ConstraintValues) -> FloatArray:
        """Return the inequality columns followed by the equality columns, one row per design."""
        return np.hstack((residuals.inequality, residuals.equality))

    policy = policy or DerivativePolicy()
    known = stacked(values)[0]
    record: DerivativeResult | None = None
    if relative_points is not None:
        result = _general_stencil_derivative(
            lambda rows: stacked(constraints(rows)),
            point,
            order=1,
            relative_points=relative_points,
            base_step=policy.jacobian_step,
            typical_x=policy.typical_x,
            use_relative_step_size=policy.use_relative_step_size,
            bounds=problem.bounds,
            value_at_point=known,
            output_width=known.size,
            evaluation_batch_size=policy.evaluation_batch_size,
            retain_record=retain_record,
        )
        jacobian = np.array(result.values[0], dtype=np.float64)
        record = result if retain_record else None
    else:
        callback, batched = _sweep_callback(
            lambda candidate_point: stacked(constraints(candidate_point))[0],
            lambda rows: stacked(constraints(rows)),
            policy.evaluation_batch_size,
        )
        jacobian, record = _jacobian_sweep(
            callback,
            point,
            base_step=policy.jacobian_step,
            typical_x=policy.typical_x,
            bounds=problem.bounds,
            value_at_point=known,
            batched=batched,
            stencil=stencil,
            use_relative_step_size=policy.use_relative_step_size,
            retain_record=retain_record,
        )
    return jacobian[:inequality_count], jacobian[inequality_count:], record


def _jacobians(
    problem: OptimizationProblem,
    point: FloatArray,
    values: ConstraintValues,
    jacobian_function: JacobianFunction | None,
    policy: DerivativePolicy | None = None,
    stencil: FirstDerivativeStencil = "three-point",
    *,
    relative_points: tuple[int, ...] | None = None,
    retain_record: bool = False,
) -> tuple[FloatArray, FloatArray, DerivativeResult | None]:
    """Return the validated inequality and equality Jacobians at one design.

    The function uses ``jacobian_function`` when it is supplied, and the numerical route of
    :func:`_constraint_jacobians` otherwise. It evaluates no constraint row at ``point`` itself.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with at least one constraint source.
    point : FloatArray
        Design inside the bounds, shape (n_variables,).
    values : ConstraintValues
        One-row residuals at ``point``. They set the expected row counts and are the base value of
        the numerical stencil.
    jacobian_function : JacobianFunction | None
        Analytic callback ``(problem, point) -> (inequality, equality)``, or None for finite
        differences.
    policy, stencil, relative_points, retain_record
        Controls of the numerical route; see :func:`_constraint_jacobians`.

    Returns
    -------
    inequality : FloatArray
        Finite Jacobian, shape (n_inequalities, n_variables).
    equality : FloatArray
        Finite Jacobian, shape (n_equalities, n_variables).
    record : DerivativeResult | None
        Record of the numerical sweep with ``retain_record``; None for ``jacobian_function``.

    Raises
    ------
    ValueError
        The problem has no constraint source, or a matrix has another shape or holds NaN or
        infinity.

    Notes
    -----
    The reuse of ``values`` saves callback rows under the evaluation budget. A noisy or stateful
    callback would give another value at a new query; the derivative then uses the value that the
    solver already holds.
    """
    _required_constraints(problem)
    record: DerivativeResult | None = None
    if jacobian_function is None:
        *matrices, record = _constraint_jacobians(
            problem,
            point,
            values,
            policy,
            stencil,
            relative_points=relative_points,
            retain_record=retain_record,
        )
    else:
        matrices = list(jacobian_function(problem, point.copy()))
    expected_inequality = (values.inequality.shape[1], point.size)
    expected_equality = (values.equality.shape[1], point.size)
    inequality = as_float_array(matrices[0], name="jacobian_function")
    equality = as_float_array(matrices[1], name="jacobian_function")
    if inequality.shape != expected_inequality or equality.shape != expected_equality:
        raise ValueError("jacobian_function returned matrices with incompatible shapes.")
    if not np.all(np.isfinite(inequality)) or not np.all(np.isfinite(equality)):
        raise ValueError("jacobian_function returned non-finite values.")
    return inequality, equality, record


def _check_gradient(
    objective: Callable[[FloatArray], float],
    objective_rows: Callable[[FloatArray], FloatArray] | None,
    point: FloatArray,
    policy: DerivativePolicy,
    gradient_function: GradientFunction | None,
    bounds: Bounds,
    *,
    value_at_point: float | None,
) -> FloatArray:
    """Return the objective gradient of the stationarity check.

    The check always uses the nominal three-point stencil. It ignores ``first_derivative_stencil``
    and ``gradient_relative_points`` of the policy and uses its other controls.

    Parameters
    ----------
    objective : Callable[[FloatArray], float]
        Scalar objective of one design.
    objective_rows : Callable[[FloatArray], FloatArray] | None
        Batch form of ``objective``. None is valid only with ``policy.evaluation_batch_size=1``.
    point : FloatArray
        Design inside ``bounds``, shape (n_variables,).
    policy : DerivativePolicy
        Step, step mode, ``typical_x``, and row cap.
    gradient_function : GradientFunction | None
        Analytic gradient, or None for finite differences.
    bounds : Bounds
        Design box; every probe stays inside it.
    value_at_point : float | None
        Known objective at ``point``, the stencil base value, or None to evaluate it.

    Returns
    -------
    FloatArray
        Finite gradient, shape (n_variables,).

    Raises
    ------
    ValueError
        The gradient is not one finite real number per variable, or ``objective_rows`` is None
        with another row cap than 1.
    """
    gradient, _ = _gradient(
        objective,
        point,
        policy.gradient_step,
        gradient_function,
        bounds,
        value_at_point=value_at_point,
        typical_x=policy.typical_x,
        objective_rows=objective_rows,
        use_relative_step_size=policy.use_relative_step_size,
        evaluation_batch_size=policy.evaluation_batch_size,
    )
    return gradient


def _constrained_has_converged(
    previous_point: FloatArray,
    next_point: FloatArray,
    previous_fun: float,
    next_objective_value: float,
    constraints: ConstraintValues,
    iteration: int,
    tolerance: float,
    convergence_function: ConvergenceFunction | None,
    *,
    require_feasible: bool,
    relative_tolerance: float,
) -> bool:
    """Apply the stop rule of one constrained iteration.

    A ``convergence_function`` replaces the default rule. It receives a :class:`ConvergenceState`
    with both designs, both objective values, the iteration, the absolute ``tolerance``, and the
    residuals at the new design, but not ``relative_tolerance``. The default rule is
    :func:`~designoptpy.point.objective_change_within_tolerance`; with ``require_feasible`` it also
    requires feasible residuals.

    Parameters
    ----------
    previous_point, next_point : FloatArray
        Designs before and after the iteration, shape (n_variables,).
    previous_fun, next_objective_value : float
        Evaluator scalars before and after the iteration.
    constraints : ConstraintValues
        One-row residuals at ``next_point``.
    iteration : int
        Completed iteration number, from 1.
    tolerance : float
        Absolute objective-change tolerance, at least 0.
    convergence_function : ConvergenceFunction | None
        Custom rule ``(state) -> bool``, or None.
    require_feasible : bool
        True also requires feasibility in the default rule.
    relative_tolerance : float
        Relative objective-change tolerance of the default rule, finite and at least 0.

    Returns
    -------
    bool
        True when the stop rule fires. This is a stop signal, not a stationarity certificate.
    """
    if convergence_function is not None:
        state = ConvergenceState(
            iteration=iteration,
            point=next_point,
            starting_point=previous_point,
            objective_value=next_objective_value,
            starting_objective_value=previous_fun,
            tolerance=tolerance,
            constraints=constraints,
        )
        return bool(convergence_function(state))
    objective_converged = objective_change_within_tolerance(
        previous_fun,
        next_objective_value,
        absolute_tolerance=tolerance,
        relative_tolerance=relative_tolerance,
    )
    return objective_converged and (not require_feasible or bool(constraints.feasible()[0]))


def _required_constraints(problem: OptimizationProblem) -> ConstraintEvaluator:
    """Return ``problem.evaluate_constraints``, or reject a problem without a constraint source.

    Raises
    ------
    ValueError
        The problem has neither a linear nor a nonlinear constraint source.
    """
    if not problem.has_constraints:
        raise ValueError("this optimizer requires constraints.")
    return problem.evaluate_constraints


def _objective_evaluator(problem: OptimizationProblem) -> ObjectiveEvaluator:
    """Return an evaluator of the scalarized objective that calls no constraint callback.

    The evaluator works on a copy of ``problem`` without constraint sources. Its default
    :class:`EvaluationOptions` give every constraint term zero weight, so the values equal those of
    the constrained problem. Objective probes of gradients, Hessians, and line searches then cost no
    constraint rows; the methods evaluate the residuals explicitly where they use them.
    """
    return ObjectiveEvaluator(replace(problem, constraints=None, linear_constraints=None))


def _objective_observation(
    evaluator: ObjectiveEvaluator, point: FloatArray, retain_evaluation: bool
) -> tuple[float, ObjectiveEvaluation | None]:
    """Evaluate the objective at one design and keep its decomposition when requested.

    Both branches make the same single objective call, so retention does not change the counts.

    Parameters
    ----------
    evaluator : ObjectiveEvaluator
        Counted evaluator of the scalarized objective.
    point : FloatArray
        Design, shape (n_variables,).
    retain_evaluation : bool
        True also returns the :class:`ObjectiveEvaluation` of the design.

    Returns
    -------
    value : float
        Evaluator scalar at ``point``.
    evaluation : ObjectiveEvaluation | None
        Decomposition of the same evaluation, or None.
    """
    if not retain_evaluation:
        return evaluator.scalar(point), None
    values, record = evaluator.evaluate_deferred(point)
    return float(values[0]), record(0)


@dataclass(slots=True, eq=False)
class _BudgetDenialRecorder:
    """Subproblem objective wrapper that keeps an evaluation-budget denial.

    The penalty and augmented-Lagrangian subproblems call the counted callbacks of the outer run.
    An inner solver can catch a budget denial and return an early MAX_EVALUATIONS result. The
    recorder keeps the denial, so the outer loop can tell an outer budget stop from the own work
    limit of the inner solver. The outer loop then stops at its last accepted design, because an
    interrupted inner solve is not evidence for outer progress.

    Attributes
    ----------
    objective : ObjectiveFunction
        Subproblem objective of design rows, shape (n_samples, n_variables).
    denial : EvaluationBudgetExceededError | None
        Last budget denial raised through ``objective``, or None.
    """

    objective: ObjectiveFunction
    denial: EvaluationBudgetExceededError | None = None

    def __call__(self, points: FloatArray) -> FloatArray | float | PenalizedObjectiveValues:
        """Return ``objective(points)``; record a budget denial before raising it again."""
        try:
            return self.objective(points)
        except EvaluationBudgetExceededError as error:
            self.denial = error
            raise


def _constrained_result(
    problem: OptimizationProblem,
    current: FloatArray,
    current_objective_value: float,
    initial_objective_value: float,
    current_constraints: ConstraintValues | None,
    history: list[ConstrainedIteration],
    status: OptimizationStatus,
    message: str,
    evaluator: ObjectiveEvaluator,
    *,
    n_iterations: int,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
    derivative_policy: DerivativePolicy | None = None,
    stationarity: StationarityOptions | None = None,
    initial_gradient: FloatArray | None = None,
    inequality_multipliers: FloatArray | None = None,
    known_derivatives: tuple[FloatArray, FloatArray, FloatArray, FloatArray] | None = None,
) -> ConstrainedOptimizationResult:
    """Build the final constrained result and verify a claimed convergence.

    When the claimed status is CONVERGED, the residuals are feasible, and ``stationarity.verify``
    is True, the function runs the stationarity check of the module docstring at ``current``. A
    failed check gives STALLED, and a budget denial inside the check gives MAX_EVALUATIONS. The
    message then states the descent rate and the threshold, the LP status of an LP that ended
    without an optimum, or the budget denial. With every
    coordinate fixed, the claim stands with the trivial evidence of
    :func:`_fixed_design_evidence`. The function does not change the status of an infeasible
    design; it only sets ``success`` False. The accounting boundary (``account_evaluations``) later
    replaces CONVERGED with INFEASIBLE when its own final feasibility check fails.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem of the run.
    current : FloatArray
        Final design, shape (n_variables,).
    current_objective_value, initial_objective_value : float
        Evaluator scalars at the final and the initial design. NaN means that the budget denied
        the initial objective batch.
    current_constraints : ConstraintValues | None
        One-row residuals at ``current``. None means that the budget denied the initial
        evaluation, so the caller passes MAX_EVALUATIONS.
    history : list[ConstrainedIteration]
        Retained iteration records.
    status : OptimizationStatus
        Status that the solver claims.
    message : str
        Message of the claimed status.
    evaluator : ObjectiveEvaluator
        Evaluator whose derivative and subproblem counters the result reports. The check adds its
        gradient evaluations to it.
    n_iterations : int
        Completed iterations; the retained history can hold fewer records.
    gradient_function, jacobian_function : GradientFunction | None, JacobianFunction | None
        Analytic derivatives of the check, or None for finite differences.
    derivative_policy : DerivativePolicy | None
        Finite-difference controls of the check; None uses the defaults.
    stationarity : StationarityOptions | None
        Options of the check; None uses the defaults, which verify.
    initial_gradient : FloatArray | None
        Objective gradient at the initial design, shape (n_variables,), for the scale
        ``max(1, ||pg_0||_inf)``. None estimates it when the check runs, which costs one gradient.
    inequality_multipliers : FloatArray | None
        Nonnegative multiplier estimates, shape (n_inequalities,), for the activity rule of
        barrier designs; or None.
    known_derivatives : tuple[FloatArray, FloatArray, FloatArray, FloatArray] | None
        Design, objective gradient, inequality Jacobian, and equality Jacobian of the last
        linearization, or None. The check reuses them, and adds no gradient evaluation, when
        ``current`` equals that design exactly and the policy uses the nominal three-point
        stencils of the check. The reuse is exact for a deterministic model.

    Returns
    -------
    ConstrainedOptimizationResult
        Result with copied designs, the qualified status, ``success`` True only for CONVERGED at
        a feasible design, and the evidence of a completed check in ``stationarity_evidence``.
    """
    stationarity = stationarity or StationarityOptions()
    derivative_policy = derivative_policy or DerivativePolicy()
    feasible = current_constraints is not None and bool(current_constraints.feasible()[0])
    has_free_coordinate = bool(np.any(problem.bounds.lower < problem.bounds.upper))
    evidence: StationarityEvidence | None = None
    claim_to_verify = (
        current_constraints is not None
        and status is OptimizationStatus.CONVERGED
        and feasible
        and stationarity.verify
    )
    if claim_to_verify and not has_free_coordinate and current_constraints is not None:
        # Every coordinate is fixed, so the projected start gradient is zero and the scale
        # max(1, ||pg_0||_inf) is exactly one; the evidence needs no evaluation.
        evidence = _fixed_design_evidence(
            current_constraints.inequality.shape[1],
            current.size,
            _descent_tolerance(stationarity, problem.constraint_tolerance),
        )
    if claim_to_verify and has_free_coordinate and current_constraints is not None:
        initial_point = _single_initial_point(problem)
        try:
            if initial_gradient is None:
                initial_gradient = _check_gradient(
                    evaluator.scalar,
                    evaluator.values,
                    initial_point,
                    derivative_policy,
                    gradient_function,
                    problem.bounds,
                    value_at_point=initial_objective_value,
                )
                evaluator.gradient_evaluations += 1
            initial_projected, _ = _projected_gradient(
                initial_gradient, initial_point, problem.bounds
            )
            scale = max(1.0, float(np.max(np.abs(initial_projected), initial=0.0)))
            # The last linearization belongs to the final design when the run ended without
            # moving; the check would compute the same derivatives again. It does so only with
            # the nominal three-point stencils of the check.
            reused = (
                known_derivatives
                if known_derivatives is not None
                and derivative_policy.first_derivative_stencil == "three-point"
                and derivative_policy.gradient_relative_points is None
                and derivative_policy.jacobian_relative_points is None
                and np.array_equal(known_derivatives[0], current)
                else None
            )
            checked = _stationarity_evidence(
                problem,
                current,
                current_constraints,
                problem.constraint_tolerance,
                evaluator.scalar,
                scale,
                objective_value=current_objective_value,
                gradient_function=gradient_function,
                jacobian_function=jacobian_function,
                policy=derivative_policy,
                options=stationarity,
                inequality_multipliers=inequality_multipliers,
                objective_rows=evaluator.values,
                known_gradient=None if reused is None else reused[1],
                known_jacobians=None if reused is None else (reused[2], reused[3]),
            )
            # Zero when the check reused the last linearization of the unchanged design.
            evaluator.gradient_evaluations += checked.gradient_evaluations
        except EvaluationBudgetExceededError as error:
            # An unverified claim is not convergence evidence: report the budget stop.
            status = OptimizationStatus.MAX_EVALUATIONS
            message = (
                "The stopping rule passed, but the evaluation budget denied a "
                f"{error.callback_kind} "
                f"batch of {error.requested_rows} rows of the stationarity check; the result "
                "keeps the last accepted design."
            )
        else:
            evidence = checked
            # A failed check always solved its LP: a blocked direction set is stationary.
            if not checked.stationary and checked.linear_program is not None:
                lp_status = checked.linear_program.status
                measure = float("nan") if checked.measure is None else checked.measure
                status = OptimizationStatus.STALLED
                message = (
                    "Stop rule fired before first-order stationarity was established: the "
                    f"verification LP ended with status {lp_status.value} and descent rate "
                    f"{measure:.3g}, above the threshold {checked.threshold:.3g}."
                    if lp_status is OptimizationStatus.OPTIMAL
                    else "Stop rule fired, but the stationarity verification LP ended with "
                    f"status {lp_status.value} instead of an optimum."
                )
    return ConstrainedOptimizationResult(
        problem=problem,
        point=current.copy(),
        objective_value=current_objective_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED and feasible,
        message=message,
        n_iterations=n_iterations,
        counts=EvaluationCounts(
            gradient=evaluator.gradient_evaluations,
            hessian=evaluator.hessian_evaluations,
            subproblems=evaluator.subproblem_evaluations,
        ),
        initial_point=_single_initial_point(problem),
        initial_objective_value=initial_objective_value,
        history=tuple(history),
        final_constraints=current_constraints,
        stationarity_evidence=evidence,
    )


def _descent_tolerance(options: StationarityOptions, tolerance: float) -> float:
    """Return ``options.tolerance``, or ``max(sqrt(tolerance), 1e-6)`` when it is None."""
    return max(float(np.sqrt(tolerance)), 1e-6) if options.tolerance is None else options.tolerance


def _fixed_design_evidence(
    inequality_count: int, dimension: int, threshold: float
) -> StationarityEvidence:
    """Return the stationary evidence of a design whose coordinates are all fixed.

    With every bound pair equal, the only direction is zero, so no derivative and no LP are
    needed. The evidence has measure 0, a zero direction, no linearization, no LP, both bound masks
    all True, an all-False inequality mask (no inequality is examined), and zero derivative counts.

    Parameters
    ----------
    inequality_count : int
        Number of inequality residuals.
    dimension : int
        Number of design variables.
    threshold : float
        Threshold to report.
    """
    return StationarityEvidence(
        stationary=True,
        measure=0.0,
        threshold=threshold,
        direction=np.zeros(dimension),
        directional_derivative=0.0,
        linearization=None,
        active_inequalities=np.zeros(inequality_count, dtype=bool),
        active_lower_bounds=np.ones(dimension, dtype=bool),
        active_upper_bounds=np.ones(dimension, dtype=bool),
        linear_program=None,
        gradient_evaluations=0,
        jacobian_evaluations=0,
    )


def verify_constrained_stationarity(
    problem: OptimizationProblem,
    point: ArrayLike,
    *,
    options: StationarityOptions | None = None,
    scale: float = 1.0,
    objective_value: float | None = None,
    constraint_values: ConstraintValues | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
    derivative_policy: DerivativePolicy | None = None,
    inequality_multipliers: ArrayLike | None = None,
) -> StationarityEvidence:
    """Test first-order stationarity of one constrained design and return the evidence.

    The function runs the stationarity check of the module docstring on a caller-supplied design.
    It computes the objective gradient and the constraint Jacobians, finds the active inequalities
    and bounds, and solves the LP for the steepest descent direction in the linearized feasible
    cone. With every coordinate fixed, it returns stationary evidence without a derivative or LP.

    Parameters
    ----------
    problem : OptimizationProblem
        Supplies the objective (scalarized as by the constrained solvers, without constraint
        terms), the constraint sources, the bounds, and ``constraint_tolerance``, which sets the
        default tolerances. Without a constraint source the cone holds only the bound
        restrictions, and the check is the projected-gradient test.
    point : array_like
        One finite design inside the bounds, shape (n_variables,) or (1, n_variables).
    options : StationarityOptions | None
        Tolerances, radius, and LP controls; None uses the defaults. ``options.verify`` has no
        effect here.
    scale : float
        Scale of the threshold ``tolerance * scale``, finite and positive. The solvers pass
        ``max(1, ||pg_0||_inf)``.
    objective_value : float | None
        Known finite objective at ``point``, the stencil base value. None lets the stencil
        evaluate it when needed.
    constraint_values : ConstraintValues | None
        One-row residuals at ``point``, also the Jacobian stencil base value. None evaluates them
        once.
    gradient_function : GradientFunction | None
        Analytic ``(scalar, point) -> gradient`` callback, or None for finite differences.
    jacobian_function : JacobianFunction | None
        Analytic ``(problem, point) -> (inequality, equality)`` callback, or None for finite
        differences.
    derivative_policy : DerivativePolicy | None
        Steps, step mode, ``typical_x``, and row cap of the finite differences; None uses the
        defaults. The check always uses the nominal three-point stencil and ignores the stencil
        choices of the policy.
    inequality_multipliers : array_like | None
        Multiplier estimates, finite and at least 0, one per inequality residual, or None. They
        add the activity rule of barrier designs.

    Returns
    -------
    StationarityEvidence
        Verdict, measure, threshold, direction, derivatives, activity masks, LP result, and
        derivative counts. The problem counters do not change.

    Raises
    ------
    TypeError
        ``options`` is not StationarityOptions, or ``derivative_policy`` is not DerivativePolicy.
    ValueError
        Before any callback: the point is not one finite design inside the bounds, ``scale`` is
        not finite and positive, ``objective_value`` is not finite, ``constraint_values`` does
        not hold one row with the residual columns of the problem, or the multiplier estimates
        are not finite, at least 0, and one per inequality residual. A derivative callback of the
        wrong form raises ValueError too.
    EvaluationBudgetExceededError
        Only inside an accounted solver call, when the budget denies a callback batch.

    Notes
    -----
    Only the outputs of a nonlinear constraint source show its residual count. A supplied
    ``constraint_values`` is therefore checked against the linear rows before any callback, and
    against the Jacobian rows when the derivatives are computed.

    Examples
    --------
    On the unit circle, ``-x1 - x2`` has no feasible descent at the touching point:

    >>> import numpy as np
    >>> from designoptpy.point import (
    ...     Bounds, NonlinearConstraints, OptimizationProblem, verify_constrained_stationarity
    ... )
    >>> problem = OptimizationProblem(
    ...     objective=lambda x: -x[:, 0] - x[:, 1],
    ...     initial_design=np.zeros(2),
    ...     bounds=Bounds([-2.0, -2.0], [2.0, 2.0]),
    ...     constraints=NonlinearConstraints(inequality=lambda x: np.sum(x**2, axis=1) - 1.0),
    ... )
    >>> evidence = verify_constrained_stationarity(problem, np.full(2, np.sqrt(0.5)))
    >>> bool(evidence.stationary), bool(evidence.active_inequalities[0])
    (True, True)
    """
    options = StationarityOptions() if options is None else options
    if not isinstance(options, StationarityOptions):
        raise TypeError("options must be StationarityOptions.")
    policy = DerivativePolicy() if derivative_policy is None else derivative_policy
    if not isinstance(policy, DerivativePolicy):
        raise TypeError("derivative_policy must be DerivativePolicy.")
    dimension = problem.bounds.dimension
    design = as_float_array(point, name="point")
    if (
        design.ndim not in (1, 2)
        or design.shape[-1] != dimension
        or design.size != dimension
        or not np.all(np.isfinite(design))
        or not bool(problem.bounds.contains(design.reshape(1, -1))[0])
    ):
        raise ValueError("point must be one finite design inside the bounds.")
    design = design.reshape(-1)
    scale = _as_real_scalar(scale, name="scale")
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale must be finite and positive.")
    if objective_value is not None:
        objective_value = _as_real_scalar(objective_value, name="objective_value")
        if not np.isfinite(objective_value):
            raise ValueError("objective_value must be finite.")
    linear = problem.linear_constraints
    linear_counts = (
        (0, 0)
        if linear is None
        else (
            0 if linear.inequality_matrix is None else linear.inequality_matrix.shape[0],
            0 if linear.equality_matrix is None else linear.equality_matrix.shape[0],
        )
    )
    if constraint_values is not None:
        counts = (constraint_values.inequality.shape[1], constraint_values.equality.shape[1])
        # A nonlinear source adds columns after the linear rows; only its outputs show how many.
        known_width = problem.constraints is None
        if constraint_values.sample_count != 1 or (
            counts != linear_counts
            if known_width
            else counts[0] < linear_counts[0] or counts[1] < linear_counts[1]
        ):
            raise ValueError(
                "constraint_values must hold one row with the residual columns of the problem."
            )
    multipliers: FloatArray | None = None
    if inequality_multipliers is not None:
        multipliers = as_float_array(inequality_multipliers, name="inequality_multipliers")
        multipliers = multipliers.reshape(-1)
        expected = (
            constraint_values.inequality.shape[1]
            if constraint_values is not None
            else linear_counts[0]
            if problem.constraints is None
            else None
        )
        if (
            not np.all(np.isfinite(multipliers))
            or np.any(multipliers < 0.0)
            or (expected is not None and multipliers.size != expected)
        ):
            raise ValueError(
                "inequality_multipliers must be finite, nonnegative, and one per inequality "
                "residual."
            )
    values = (
        problem.evaluate_constraints(design.reshape(1, -1))
        if constraint_values is None
        else constraint_values
    )
    if multipliers is not None and multipliers.size != values.inequality.shape[1]:
        raise ValueError(
            "inequality_multipliers must be finite, nonnegative, and one per inequality residual."
        )
    tolerance = problem.constraint_tolerance
    if not np.any(problem.bounds.lower < problem.bounds.upper):
        return _fixed_design_evidence(
            values.inequality.shape[1], dimension, _descent_tolerance(options, tolerance) * scale
        )
    evaluator = _objective_evaluator(problem)
    return _stationarity_evidence(
        problem,
        design,
        values,
        tolerance,
        evaluator.scalar,
        scale,
        objective_value=objective_value,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
        policy=policy,
        options=options,
        inequality_multipliers=multipliers,
        objective_rows=evaluator.values,
    )


def _stationarity_evidence(
    problem: OptimizationProblem,
    point: FloatArray,
    values: ConstraintValues,
    tolerance: float,
    objective: Callable[[FloatArray], float],
    scale: float,
    *,
    objective_value: float | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
    policy: DerivativePolicy | None = None,
    options: StationarityOptions | None = None,
    inequality_multipliers: FloatArray | None = None,
    objective_rows: Callable[[FloatArray], FloatArray] | None = None,
    known_gradient: FloatArray | None = None,
    known_jacobians: tuple[FloatArray, FloatArray] | None = None,
) -> StationarityEvidence:
    """Run the stationarity check of the module docstring at one design, without input validation.

    This is the core of :func:`verify_constrained_stationarity` and of the final check of the
    solvers. It also takes the solver inputs ``objective_rows``, ``known_gradient``, and
    ``known_jacobians``.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose bounds and constraint sources define the cone. Without residual columns, no
        Jacobian is evaluated and the cone holds only the bound restrictions.
    point : FloatArray
        Design inside the bounds, shape (n_variables,).
    values : ConstraintValues
        One-row residuals at ``point``; also the Jacobian stencil base value.
    tolerance : float
        Constraint tolerance of the problem, at least 0; it sets the default tolerances.
    objective : Callable[[FloatArray], float]
        Scalar objective of one design.
    scale : float
        Threshold scale, at least 1 in the solvers.
    objective_value : float | None
        Known objective at ``point``, or None to evaluate it when needed.
    gradient_function, jacobian_function
        Analytic derivatives, or None for finite differences.
    policy : DerivativePolicy | None
        Finite-difference controls; None uses the defaults.
    options : StationarityOptions | None
        Options of the check; None uses the defaults.
    inequality_multipliers : FloatArray | None
        Multiplier estimates, one per inequality residual, or None.
    objective_rows : Callable[[FloatArray], FloatArray] | None
        Batch form of ``objective``. None is valid only with ``policy.evaluation_batch_size=1``.
    known_gradient : FloatArray | None
        Objective gradient at ``point`` that the caller holds, or None to estimate it.
    known_jacobians : tuple[FloatArray, FloatArray] | None
        Inequality and equality Jacobians at ``point`` that the caller holds, or None.

    Returns
    -------
    StationarityEvidence
        Evidence of the check. ``linear_program`` is None when active bounds block every
        direction. A derivative count is 1 when this call computed the derivative, and 0 when it
        used a known one or the problem has no residual column.
    """
    options = options or StationarityOptions()
    threshold = _descent_tolerance(options, tolerance) * scale
    active_tolerance = (
        max(tolerance, 1e-8)
        if options.active_set_tolerance is None
        else options.active_set_tolerance
    )
    # A bound is active within active_tolerance times its finite width (one for an infinite or
    # zero width). A fixed coordinate (equal bounds) is active at both bounds.
    lower_bound, upper_bound = problem.bounds.lower, problem.bounds.upper
    width = upper_bound - lower_bound
    bound_scale = np.where(np.isfinite(width) & (width > 0.0), width, 1.0)
    fixed = lower_bound == upper_bound
    active_lower = fixed | (point - lower_bound <= active_tolerance * bound_scale)
    active_upper = fixed | (upper_bound - point <= active_tolerance * bound_scale)

    policy = policy or DerivativePolicy()
    gradient = (
        _check_gradient(
            objective,
            objective_rows,
            point,
            policy,
            gradient_function,
            problem.bounds,
            value_at_point=objective_value,
        )
        if known_gradient is None
        else known_gradient
    )
    jacobian_evaluations = 0
    if values.inequality.shape[1] + values.equality.shape[1] == 0:
        inequality = equality = np.empty((0, point.size))
    elif known_jacobians is not None:
        inequality, equality = known_jacobians
    else:
        inequality, equality, _ = _jacobians(problem, point, values, jacobian_function, policy)
        jacobian_evaluations = 1
    # Copies: an analytic callback can reuse its output buffers.
    linearization = ConstraintLinearization(
        point=point,
        objective_gradient=gradient,
        inequality_jacobian=inequality,
        equality_jacobian=equality,
    )
    active = values.inequality.reshape(-1) >= -active_tolerance
    if inequality_multipliers is not None and inequality.shape[0] > 0:
        multiplier_term = as_float_array(
            inequality_multipliers, name="inequality_multipliers"
        ).reshape(-1) * np.max(np.abs(inequality), axis=1)
        active = active | (multiplier_term > threshold)
    # Sign restrictions only at active bounds: no p_i (d_i > 0) at the upper bound and no q_i
    # (d_i < 0) at the lower bound. A fixed coordinate has neither, so d_i = 0. The LP keeps only
    # the allowed parts; a blocked part is zero.
    positive = ~active_upper
    negative = ~active_lower
    gradient_evaluations = int(known_gradient is None)
    if not np.any(positive) and not np.any(negative):
        # Every coordinate is blocked in both directions: d = 0 is the only direction.
        return StationarityEvidence(
            stationary=True,
            measure=0.0,
            threshold=threshold,
            direction=np.zeros(point.size),
            directional_derivative=0.0,
            linearization=linearization,
            active_inequalities=active,
            active_lower_bounds=active_lower,
            active_upper_bounds=active_upper,
            linear_program=None,
            gradient_evaluations=gradient_evaluations,
            jacobian_evaluations=jacobian_evaluations,
        )
    active_rows = inequality[active]
    signed_columns = np.hstack((active_rows[:, positive], -active_rows[:, negative]))
    column_count = signed_columns.shape[1]
    result = simplex(
        np.concatenate((gradient[positive], -gradient[negative])),
        0.0,
        np.vstack((signed_columns, np.ones((1, column_count)))),
        np.concatenate((np.zeros(active_rows.shape[0]), [options.radius])),
        np.hstack((equality[:, positive], -equality[:, negative])),
        np.zeros(equality.shape[0]),
        np.zeros(column_count),
        np.full(column_count, options.radius),
        # Only the status and the value are read, so no pivot record is retained.
        options=SimplexOptions(
            max_iterations=options.simplex_max_iterations,
            tolerance=options.simplex_tolerance,
            pivot_rule=options.simplex_pivot_rule,
            retain_tableau=False,
            history_limit=0,
        ),
    )
    slope = float(result.objective_value)
    measure = max(0.0, -slope) / options.radius if np.isfinite(slope) else None
    stationary = (
        result.status is OptimizationStatus.OPTIMAL and measure is not None and measure <= threshold
    )
    # d = p - q: the LP point holds the allowed p parts, then the allowed q parts.
    direction = np.zeros(point.size)
    split = int(np.count_nonzero(positive))
    direction[positive] += result.point[:split]
    direction[negative] -= result.point[split:]
    return StationarityEvidence(
        stationary=bool(stationary),
        measure=measure,
        threshold=threshold,
        direction=direction,
        directional_derivative=slope if np.isfinite(slope) else None,
        linearization=linearization,
        active_inequalities=active,
        active_lower_bounds=active_lower,
        active_upper_bounds=active_upper,
        linear_program=result,
        gradient_evaluations=gradient_evaluations,
        jacobian_evaluations=jacobian_evaluations,
    )
