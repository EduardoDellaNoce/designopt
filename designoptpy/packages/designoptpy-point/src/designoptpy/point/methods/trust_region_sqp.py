# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Trust-region sequential quadratic programming (SQP) with Byrd-Omojokun steps.

A normal dogleg step reduces the norm of the linearized constraints.
Conjugate gradients then minimize a quadratic model of the Lagrangian in
the null space of the constraint Jacobian. This tangential step preserves
the predicted constraint improvement. The trust region limits the combined
step. The merit adds a penalty times the Euclidean constraint norm to the
objective. The dogleg and merit divide each constraint by the larger of
one and its initial scaled Jacobian row norm. This balances rows with different
physical units. The penalty increases when the predicted feasibility gain must
pay for an objective increase. The ratio of observed to predicted merit
reduction controls acceptance and the next radius.

Positive slacks turn inequalities into equalities. A logarithmic barrier
keeps slacks and free variables inside finite bounds. Relative slack
steps measure each change in units of its current slack. Free coordinates
use the larger of one and the initial absolute value as their scale.
Bound curvature reduces this scale near the boundary. A fraction of
the distance to each bound limits the step. The barrier weight decreases
as the perturbed Karush-Kuhn-Tucker (KKT) equations approach stationarity.
With only equalities and no finite bounds, the barrier vanishes.

The method assumes smooth functions and locally regular constraints.
A small radius alone cannot establish stationarity. Residuals and a
separate linear program check first-order conditions at the final design.
Neither test proves a minimum. Poor scaling or dependent constraints
can limit attainable accuracy. The dense model suits small problems.
See Byrd, Hribar and Nocedal (1999) and Nocedal and Wright, section 18.5.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import Bounds, NonlinearConstraints, OptimizationProblem
>>> from designoptpy.point.methods.trust_region_sqp import trust_region_sqp
>>> problem = OptimizationProblem(
...     lambda x: (x[:, 0] - 2)**2, np.array([0.]), Bounds([-3.], [3.]),
...     NonlinearConstraints(inequality=lambda x: x[:, 0] - 1),
... )
>>> result = trust_region_sqp(problem)
>>> result.success and bool(np.isclose(result.point[0], 1))
True
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Literal

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.differentiation import DerivativePolicy, damped_bfgs_hessian_update
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods._barrier import (
    BarrierKkt,
    LagrangianHessian,
    barrier_fraction,
    barrier_kkt,
    bound_rows,
    factor_kkt,
    fraction_to_boundary,
    lagrangian_hessian,
    linearize,
    max_abs,
    meets_tolerances,
    mehrotra_probe,
    push_inside,
    reduce_mu,
)
from designoptpy.point.methods._byrd_omojokun import merit_prediction, normal_step, tangential_step
from designoptpy.point.methods._gradient import (
    GradientFunction,
    _budget_message,
    _single_initial_point,
)
from designoptpy.point.methods.constrained import (
    JacobianFunction,
    StationarityOptions,
    _constrained_result,
    _objective_observation,
)
from designoptpy.point.methods.trust_region import _sr1_update
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    ConstraintLinearization,
    EvaluationBudgetExceededError,
    ObjectiveEvaluation,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class TrustRegionSqpOptions(ImmutableArrayRecord):
    """Controls for :func:`trust_region_sqp`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    mu_strategy : {"monotone", "adaptive"}, default="monotone"
        Barrier reduction by Fiacco-McCormick or by Mehrotra probing.
    initial_mu : float, default=0.1
        Finite positive initial barrier parameter.
    hessian : {"exact", "bfgs", "sr1"}, default="exact"
        Recompute Lagrangian curvature by callback or finite differences.
        "bfgs" uses damped Broyden-Fletcher-Goldfarb-Shanno updates.
        "sr1" uses symmetric rank-one updates, which allow negative curvature.
        Tradeoff: both updates save derivative calls but can need more iterations.
    initial_radius : float, default=1.0
        Positive finite initial radius in scaled step coordinates.
    minimum_radius : float, default=1e-12
        Positive finite smallest permitted radius, at most initial_radius.
    maximum_radius : float, default=1e6
        Positive finite upper limit on radius growth, at least initial_radius.
    bound_push : float, default=0.01
        Initial interior margin in (0, 0.5). It scales with the larger of one
        and the absolute bound, capped at this fraction of the interval width.
        Slacks start at the larger of one and the initial inequality margin.
    tolerance : float, default=1e-6
        Positive finite bound on the scaled KKT error.
    constraint_tolerance : float, default=1e-6
        Positive finite bound on the primal residual. The original constraint
        tolerances also apply.
    complementarity_tolerance : float, default=1e-6
        Positive finite bound on unscaled complementarity.
    max_iterations : int, default=200
        Nonnegative limit on trial steps, including rejected trials.
    max_evaluations : int | None, default=None
        Positive combined objective and nonlinear constraint row cap.
        None adds no limit to the problem budget.
    stationarity : StationarityOptions, default=StationarityOptions()
        Mandatory verification controls.
    derivative_policy : DerivativePolicy, default=DerivativePolicy()
        Finite-difference controls when an analytic derivative is absent.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Only the scalarizer may change. The barrier handles constraints.
    history_stride : int, default=1
        Positive spacing between retained records. The first and newest also stay.
    history_limit : int | None, default=None
        Nonnegative limit on retained records. None keeps all selected records.
    retain_evaluations : bool, default=True
        Keep the accepted objective decomposition in each iteration.
    retain_derivatives : bool, default=True
        Keep the starting linearization in each iteration.
    stop_callback : StopCallback | None, default=None
        Receives every completed record. True stops before a convergence claim.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type, value or combination.
    """

    mu_strategy: Literal["monotone", "adaptive"] = "monotone"
    initial_mu: float = 0.1
    hessian: Literal["exact", "bfgs", "sr1"] = "exact"
    initial_radius: float = 1.0
    minimum_radius: float = 1e-12
    maximum_radius: float = 1e6
    bound_push: float = 1e-2
    tolerance: float = 1e-6
    constraint_tolerance: float = 1e-6
    complementarity_tolerance: float = 1e-6
    max_iterations: int = 200
    max_evaluations: int | None = None
    stationarity: StationarityOptions = field(default_factory=StationarityOptions)
    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = True
    retain_derivatives: bool = True
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check types and domains before evaluating a design."""
        _normalize_real_fields(self)
        for name, choices in (
            ("mu_strategy", ("monotone", "adaptive")),
            ("hessian", ("exact", "bfgs", "sr1")),
        ):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string.")
            object.__setattr__(self, name, parse_choice(value, choices, name=name))
        for name in (
            "tolerance",
            "constraint_tolerance",
            "complementarity_tolerance",
            "initial_mu",
            "initial_radius",
            "minimum_radius",
            "maximum_radius",
            "bound_push",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if self.bound_push >= 0.5:
            raise ValueError("bound_push must be below 0.5.")
        if not self.minimum_radius <= self.initial_radius <= self.maximum_radius:
            raise ValueError("Require minimum_radius <= initial_radius <= maximum_radius.")
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.max_evaluations is not None:
            validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        for name, kind in (
            ("retain_evaluations", bool),
            ("retain_derivatives", bool),
            ("stationarity", StationarityOptions),
            ("derivative_policy", DerivativePolicy),
            ("evaluation", EvaluationOptions),
        ):
            if not isinstance(getattr(self, name), kind):
                raise TypeError(f"{name} must be {kind.__name__}.")
        if self.evaluation != EvaluationOptions(scalarizer=self.evaluation.scalarizer):
            raise ValueError("Only evaluation.scalarizer can change for trust_region_sqp.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TrustRegionSqpIteration(ConstrainedIteration):
    """One trial and the design retained after its merit test.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    mu : float
        Barrier weight of the trial. Zero without finite bounds or slacks.
    radius : float
        Trust radius before the trial.
    normal_step, tangential_step : ndarray
        Proposed steps in scaled coordinates, before the boundary limit.
        Free variables precede inequality slacks.
    scale : ndarray
        Coordinate factors converting scaled steps to physical displacements.
    step_fraction : float
        Fraction of the proposed step tested inside the bounds.
    penalty : float
        Weight of the constraint norm in the merit.
    predicted_reduction : float
        Predicted merit reduction for the trial.
    reduction_ratio : float | None
        Actual reduction divided by the prediction. None when unavailable.
    accepted : bool
        True if the trial replaced the previous design.
    kkt : BarrierKkt
        Residuals at the starting design.
    linearization : ConstraintLinearization | None
        Original derivatives at the start, or None when omitted.
    """

    mu: float
    radius: float
    normal_step: FloatArray
    tangential_step: FloatArray
    scale: FloatArray
    step_fraction: float
    penalty: float
    predicted_reduction: float
    reduction_ratio: float | None
    accepted: bool
    kkt: BarrierKkt
    linearization: ConstraintLinearization | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TrustRegionSqpResult(ConstrainedOptimizationResult):
    """Result of :func:`trust_region_sqp`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    kkt : BarrierKkt | None
        Original problem residuals at the returned design. None when unavailable.
        CONVERGED requires the residual tests, feasibility and verified stationarity.
        INFEASIBLE indicates an infeasible stationary candidate.
        It gives no proof of infeasibility.
    radius : float
        Trust radius after the last update.
    reduction_ratio : float | None
        Merit ratio of the last trial. None without a finite ratio.
    """

    radius: float
    reduction_ratio: float | None
    kkt: BarrierKkt | None = None


def trust_region_sqp(
    problem: OptimizationProblem,
    *,
    options: TrustRegionSqpOptions | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
    hessian_function: LagrangianHessian | None = None,
) -> TrustRegionSqpResult:
    """Minimize a smooth objective with trust-region sequential quadratic programming.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous starting design with optional bounds and constraints.
    options : TrustRegionSqpOptions | None
        None uses TrustRegionSqpOptions().
    gradient_function : GradientFunction | None
        Optional (scalar, point) callback returning the objective gradient.
    jacobian_function : JacobianFunction | None
        Optional (problem, point) callback returning inequality and equality
        Jacobians with one row per residual and one column per variable.
    hessian_function : callable | None
        Optional (point, inequality_multipliers, equality_multipliers) callback
        returning the finite symmetric Lagrangian Hessian in design coordinates.
        Requires hessian="exact". None uses bound-aware finite differences.

    Returns
    -------
    TrustRegionSqpResult
        Last accepted design, witnesses, residuals and retained iterations.

    Raises
    ------
    TypeError, ValueError
        Invalid options, derivative outputs, integer variables or multiple starting designs.
    """
    options = TrustRegionSqpOptions() if options is None else options
    if not isinstance(options, TrustRegionSqpOptions):
        raise TypeError("options must be TrustRegionSqpOptions.")
    if hessian_function is not None and options.hessian != "exact":
        raise ValueError("hessian_function requires hessian='exact'.")
    for name, callback in (
        ("gradient_function", gradient_function),
        ("jacobian_function", jacobian_function),
        ("hessian_function", hessian_function),
    ):
        if callback is not None and not callable(callback):
            raise TypeError(f"{name} must be callable.")
    capped = (
        problem
        if options.max_evaluations is None
        else with_row_cap(problem, options.max_evaluations)
    )
    result = _trust_region_sqp(
        capped,
        options=options,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
        hessian_function=hessian_function,
    )
    return result if problem is capped else replace(result, problem=problem)


@dataclass(slots=True)
class _Observation:
    point: FloatArray
    value: float
    constraints: ConstraintValues
    evaluation: ObjectiveEvaluation | None
    primal: FloatArray


def _residual(observation: _Observation, n: int) -> FloatArray:
    values = observation.constraints
    residual: FloatArray = np.r_[values.inequality[0] + observation.primal[n:], values.equality[0]]
    return residual


@account_evaluations
def _trust_region_sqp(
    problem: OptimizationProblem,
    *,
    options: TrustRegionSqpOptions,
    gradient_function: GradientFunction | None,
    jacobian_function: JacobianFunction | None,
    hessian_function: LagrangianHessian | None,
) -> TrustRegionSqpResult:
    start = _single_initial_point(problem)
    evaluator = ObjectiveEvaluator(
        replace(problem, constraints=None, linear_constraints=None), options.evaluation
    )
    free = problem.bounds.lower < problem.bounds.upper
    n = int(free.sum())
    history: list[ConstrainedIteration] = []
    initial_value = float("nan")
    current: _Observation | None = None
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    completed = 0
    evidence: BarrierKkt | None = None
    initial_gradient: FloatArray | None = None
    radius = options.initial_radius
    penalty = 1.0
    ratio: float | None = None
    known = None
    inequality_multipliers: FloatArray | None = None

    try:
        # Keep the original observation for the stationarity scale and workflow selection.
        initial_value, evaluation = _objective_observation(
            evaluator, start, options.retain_evaluations
        )
        constraints = problem.evaluate_constraints(start)
        current = _Observation(start, initial_value, constraints, evaluation, start[free])
        if not np.isfinite(initial_value):
            raise FloatingPointError("The initial objective is not finite.")
        point = push_inside(start, problem.bounds, options.bound_push)
        if not np.array_equal(point, start) and options.max_iterations > 0:
            value, evaluation = _objective_observation(evaluator, point, options.retain_evaluations)
            constraints = problem.evaluate_constraints(point)
            if not np.isfinite(value):
                raise FloatingPointError("The interior starting objective is not finite.")
            current = _Observation(point, value, constraints, evaluation, point[free])

        # Free coordinates precede the positive inequality slacks.
        m = constraints.inequality.shape[1]
        r = m + constraints.equality.shape[1]
        # A tiny slack would almost erase its Jacobian column in relative coordinates.
        slacks = np.maximum(-constraints.inequality[0], 1.0)
        current.primal = np.r_[current.primal, slacks]
        lower = np.r_[problem.bounds.lower[free], np.zeros(m)]
        upper = np.r_[problem.bounds.upper[free], np.full(m, np.inf)]
        rows, rhs = bound_rows(lower, upper)
        y = np.zeros(r)
        z = (
            options.initial_mu / (rows @ current.primal - rhs)
            if options.max_iterations
            else np.ones(len(rows))
        )
        mu = options.initial_mu if z.size else 0.0
        floor = min(options.tolerance, options.complementarity_tolerance) * 0.001
        hessian = np.eye(n)
        previous: ConstraintLinearization | None = None
        derivatives: ConstraintLinearization | None = None
        typical = np.maximum(1.0, np.abs(current.point[free]))
        if not n:
            violation = float(constraints.violation(0)[0])
            evidence = BarrierKkt(violation, 0, 0, violation, violation)
            if meets_tolerances(
                evidence,
                constraints,
                options.tolerance,
                options.constraint_tolerance,
                options.complementarity_tolerance,
            ):
                status = OptimizationStatus.CONVERGED
                message = "The only design satisfies the constraints."
            elif not constraints.feasible()[0]:
                status = OptimizationStatus.INFEASIBLE
                message = "The only design violates the constraints."
            else:
                status = OptimizationStatus.STALLED
                message = "The fixed design fails the requested residual tolerance."

        while n and options.max_iterations > 0:
            primal = current.primal
            distances = rows @ primal - rhs
            if not np.isfinite(distances).all() or np.any(distances <= 0):
                raise FloatingPointError("A positive finite bound distance is unavailable.")

            # Rejected trials change the radius but reuse the same derivatives.
            refresh = derivatives is None
            if derivatives is None:
                derivatives = linearize(
                    problem,
                    evaluator,
                    current.point,
                    current.value,
                    current.constraints,
                    options.derivative_policy,
                    gradient_function,
                    jacobian_function,
                )
                if completed == 0 and np.array_equal(start, current.point):
                    initial_gradient = derivatives.objective_gradient
                known = (
                    current.point,
                    derivatives.objective_gradient,
                    derivatives.inequality_jacobian,
                    derivatives.equality_jacobian,
                )
            residual = _residual(current, n)
            jacobian = np.column_stack(
                (
                    np.vstack((derivatives.inequality_jacobian, derivatives.equality_jacobian))[
                        :, free
                    ],
                    np.eye(r, m),
                )
            )
            gradient = np.r_[derivatives.objective_gradient[free], np.zeros(m)]
            # A feasible equality-constrained start can already be stationary.
            if (
                completed == 0
                and not z.size
                and r
                and max_abs(residual) <= options.constraint_tolerance
            ):
                y = np.linalg.lstsq(jacobian.T, -gradient, rcond=None)[0]
            dual = gradient + jacobian.T @ y - rows.T @ z
            evidence = barrier_kkt(residual, dual, distances, y, z, mu)
            inequality_multipliers = np.maximum(0, y[:m])
            if meets_tolerances(
                evidence,
                current.constraints,
                options.tolerance,
                options.constraint_tolerance,
                options.complementarity_tolerance,
            ):
                status = OptimizationStatus.CONVERGED
                message = "The scaled KKT error and unscaled residual tests passed."
                break
            if completed >= options.max_iterations:
                break

            # Both secant endpoints use the current Lagrange multipliers.
            if refresh and options.hessian == "exact":
                full = lagrangian_hessian(
                    problem,
                    evaluator,
                    current.point,
                    current.value,
                    current.constraints,
                    y,
                    options.derivative_policy,
                    hessian_function,
                )
                hessian = full[np.ix_(free, free)]
            elif refresh and previous is not None:
                dx = (current.point - previous.point)[free]
                change = derivatives.objective_gradient - previous.objective_gradient
                change += (derivatives.inequality_jacobian - previous.inequality_jacobian).T @ y[:m]
                change += (derivatives.equality_jacobian - previous.equality_jacobian).T @ y[m:]
                if np.any(dx):
                    if options.hessian == "sr1":
                        hessian, _ = _sr1_update(hessian, dx, change[free])
                    else:
                        hessian, _ = damped_bfgs_hessian_update(hessian, dx, change[free])

            # Eliminate bound duals. Their curvature also scales variables near a bound.
            diagonal = (rows * rows).T @ (z / distances)
            augmented = np.diag(diagonal)
            augmented[:n, :n] += hessian
            if mu > floor and evidence.barrier_error <= 10 * mu:
                probe = None
                if options.mu_strategy == "adaptive":
                    factors, _ = factor_kkt(augmented, jacobian, mu)
                    evaluator.subproblem_evaluations += 1
                    affine = factors.solve(np.r_[-gradient - jacobian.T @ y, -residual])
                    change_d = rows @ affine[: primal.size]
                    probe = mehrotra_probe(distances, z, change_d, -z * (1 + change_d / distances))
                mu = reduce_mu(mu, floor, probe)
                evidence = barrier_kkt(residual, dual, distances, y, z, mu)
                radius = max(radius, options.initial_radius)
                penalty = 1.0

            scale = np.r_[1 / np.sqrt(1 / typical**2 + diagonal[:n]), primal[n:]]
            scaled_j = jacobian * scale
            # Normalize large rows in both the dogleg and the merit. Keep the
            # physical residuals for the convergence tests.
            if not completed:
                weights = 1 / np.maximum(1.0, np.hypot.reduce(scaled_j, axis=1))
            scaled_j *= weights[:, None]
            scaled_residual = residual * weights
            scaled_g = (gradient - rows.T @ (mu / distances)) * scale
            scaled_h = scale[:, None] * augmented * scale
            if not all(np.isfinite(a).all() for a in (scaled_j, scaled_g, scaled_h)):
                raise FloatingPointError("The scaled model is unavailable.")

            # The normal dogleg reduces infeasibility. Projected conjugate gradients use
            # the remaining radius for descent without losing that linearized gain.
            evaluator.subproblem_evaluations += 1
            normal = normal_step(scaled_residual, scaled_j, radius)
            tangent = tangential_step(scaled_g, scaled_h, scaled_j, normal, radius)
            proposed = normal + tangent
            tau = barrier_fraction(mu)
            alpha = fraction_to_boundary(distances, rows @ (scale * proposed), tau)
            candidate = primal + scale * (alpha * proposed)
            trial_distances = rows @ candidate - rhs
            step = (candidate - primal) / scale
            model_change = float(step @ (scaled_g + 0.5 * (scaled_h @ step)))
            norm = float(np.hypot.reduce(scaled_residual))
            gain = norm - float(np.hypot.reduce(scaled_residual + scaled_j @ step))
            trial_penalty, prediction = merit_prediction(model_change, gain, penalty)
            if not np.isfinite(prediction):
                raise FloatingPointError("The merit prediction is unavailable.")

            # Compare the real and predicted reductions at the same barrier weight.
            accepted = False
            ratio = None
            if prediction > 0 and np.all(trial_distances > 0):
                trial_point = current.point.copy()
                trial_point[free] = candidate[:n]
                value, evaluation = _objective_observation(
                    evaluator, trial_point, options.retain_evaluations
                )
                constraints = problem.evaluate_constraints(trial_point)
                trial = _Observation(trial_point, value, constraints, evaluation, candidate)
                improvement = norm - float(np.hypot.reduce(_residual(trial, n) * weights))
                actual = (
                    current.value - value + mu * float(np.sum(np.log(trial_distances / distances)))
                )
                actual += trial_penalty * improvement
                agreement = actual / prediction
                ratio = agreement if np.isfinite(agreement) else None
                accepted = ratio is not None and ratio >= 0.1
                if accepted:
                    # Recover the duals of the quadratic subproblem and keep z positive.
                    y = (
                        weights
                        * np.linalg.lstsq(scaled_j.T, -scaled_g - scaled_h @ step, rcond=None)[0]
                    )
                    dz = (mu - z * (rows @ (candidate - primal))) / distances - z
                    z += fraction_to_boundary(z, dz, tau) * dz
                    if np.any(z <= 0) or not np.isfinite(z).all():
                        raise FloatingPointError(
                            "A positive finite bound multiplier is unavailable."
                        )
                    current = trial
                    penalty = trial_penalty

            # A change in the barrier weight can require only a dual update,
            # for example at the center of a symmetric interval.
            if not np.any(step) and z.size:
                z = mu / distances
                y = np.linalg.lstsq(jacobian.T, rows.T @ z - gradient, rcond=None)[0]

            trial_radius = radius
            if ratio is None or ratio < 0.25:
                radius *= 0.25
                if accepted:
                    radius = max(radius, options.minimum_radius)
            elif ratio >= 0.75 and np.hypot.reduce(step) >= 0.8 * radius:
                radius = min(options.maximum_radius, 2 * radius)

            completed += 1
            record = TrustRegionSqpIteration(
                iteration=completed,
                point=current.point,
                objective_value=current.value,
                constraints=current.constraints,
                evaluation=current.evaluation,
                mu=mu,
                radius=trial_radius,
                normal_step=normal,
                tangential_step=tangent,
                scale=scale,
                step_fraction=alpha,
                penalty=trial_penalty,
                predicted_reduction=prediction,
                reduction_ratio=ratio,
                accepted=accepted,
                kkt=evidence,
                linearization=derivatives if options.retain_derivatives else None,
            )
            history.append(record)
            _retain_history(history, options.history_stride, options.history_limit)
            if accepted:
                previous = derivatives
                derivatives = evidence = None
            if options.stop_callback is not None and options.stop_callback(record):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if radius < options.minimum_radius and not accepted and derivatives is not None:
                # A failed normal step alone does not establish local infeasibility.
                # Check the projected gradient of the squared original violation.
                violation = np.r_[
                    np.maximum(current.constraints.inequality[0], 0),
                    current.constraints.equality[0],
                ]
                slope = jacobian[:, :n].T @ violation
                if not np.isfinite(slope).all():
                    raise FloatingPointError("The violation gradient is unavailable.")
                projected = np.clip(primal[:n] - slope, lower[:n], upper[:n])
                if (
                    not current.constraints.feasible()[0]
                    and max_abs(violation) > options.constraint_tolerance
                    and max_abs(projected - primal[:n]) <= options.tolerance
                ):
                    status = OptimizationStatus.INFEASIBLE
                    message = (
                        "The normal step ended at an infeasible stationary candidate. "
                        "This is not a proof of infeasibility."
                    )
                    break
                status = OptimizationStatus.STALLED
                message = "The trust radius fell below its minimum before the KKT tests passed."
                break

    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        status = OptimizationStatus.NUMERICAL_ERROR
        message = str(error)

    result = _constrained_result(
        problem,
        start if current is None else current.point,
        initial_value if current is None else current.value,
        initial_value,
        None if current is None else current.constraints,
        history,
        status,
        message,
        evaluator,
        n_iterations=completed,
        stationarity=options.stationarity,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
        derivative_policy=options.derivative_policy,
        initial_gradient=initial_gradient,
        inequality_multipliers=inequality_multipliers,
        known_derivatives=known,
    )
    return TrustRegionSqpResult(
        **{item.name: getattr(result, item.name) for item in fields(result) if item.init},
        kkt=evidence,
        radius=radius,
        reduction_ratio=ratio,
    )
