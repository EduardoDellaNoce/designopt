# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Primal-dual interior-point minimization with a filter line search.

For smooth problems, the method follows stationary points of a logarithmic
barrier as its weight mu decreases. It introduces positive slacks s for
inequalities g <= 0, so that c = (g + s, h) includes the equalities h.
It removes fixed coordinates. Every finite bound on the remaining variables
and slacks contributes a positive distance d and a dual variable z.
The perturbed Karush-Kuhn-Tucker (KKT) equations require feasibility,
stationarity and d * z = mu componentwise.

Eliminating the bound multiplier steps gives a symmetric indefinite Newton
system. A Bunch-Kaufman factorization counts its positive and negative
eigenvalues (its inertia). A primal diagonal shift repairs insufficient
curvature along the constraint surface. A negative dual shift regularizes
dependent constraint rows. Separate step limits keep distances and bound
multipliers positive.

The filter of Fletcher and Leyffer accepts progress in either the sum of
absolute residuals or the barrier objective. Close to feasibility, a descent
direction with sufficient predicted reduction switches to an Armijo test.
A second-order correction addresses constraint curvature after a rejected
trial. If the search fails away from feasibility, restoration introduces
positive p and q with c - p + q = 0. Minimizing the sum of p and q with
a decreasing quadratic proximity term targets the one-norm of c.
The same Newton loop solves this auxiliary problem.

The monotone strategy reduces mu after the perturbed equations pass their
accuracy test. Mehrotra probing instead estimates a target from the predicted
complementarity of an affine step. The final zero-target test and an independent
linear program check first-order stationarity. Neither proves a minimum.
Accuracy depends on problem scaling, derivative accuracy and constraint
regularity. The dense matrices suit small to medium problems. See Wächter
and Biegler (2006), doi:10.1007/s10107-004-0559-y.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import Bounds, NonlinearConstraints, OptimizationProblem
>>> from designoptpy.point.methods.interior_point import interior_point
>>> problem = OptimizationProblem(
...     lambda x: (x[:, 0] - 2)**2, np.array([0.]), Bounds(np.array([-3.]), np.array([3.])),
...     NonlinearConstraints(inequality=lambda x: x[:, 0] - 1),
... )
>>> result = interior_point(problem)
>>> result.success and bool(np.isclose(result.point[0], 1))
True
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Literal

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.differentiation import DerivativePolicy, damped_bfgs_hessian_update
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.factorization import BunchKaufmanFactorization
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
class InteriorPointOptions(ImmutableArrayRecord):
    """Controls for :func:`interior_point`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    mu_strategy : {"monotone", "adaptive"}, default="monotone"
        Barrier reduction by Fiacco-McCormick or by Mehrotra probing.
    initial_mu : float, default=0.1
        Finite positive initial barrier parameter.
    hessian : {"exact", "bfgs", "lbfgs"}, default="exact"
        Recompute Lagrangian curvature by callback or finite differences.
        The alternatives use damped Broyden-Fletcher-Goldfarb-Shanno updates.
        The limited-memory variant rebuilds the dense matrix from recent pairs.
        Tradeoff: updates save derivative calls but can need more iterations
        and can miss negative curvature.
    memory : int, default=10
        Positive number of recent pairs for "lbfgs".
    bound_push : float, default=0.01
        Initial interior margin in (0, 0.5). It scales with the larger of one
        and the absolute bound, capped at this fraction of the interval width.
        It also sets the minimum initial slack.
    tolerance : float, default=1e-6
        Positive finite bound on the scaled KKT error.
    constraint_tolerance : float, default=1e-6
        Positive finite bound on the primal residual. The original constraint
        tolerances also apply.
    complementarity_tolerance : float, default=1e-6
        Positive finite bound on unscaled complementarity.
    max_iterations : int, default=200
        Nonnegative limit on Newton iterations, including restoration.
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
    hessian: Literal["exact", "bfgs", "lbfgs"] = "exact"
    memory: int = 10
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
            ("hessian", ("exact", "bfgs", "lbfgs")),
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
            "bound_push",
        ):
            value = getattr(self, name)
            if value is None or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if self.bound_push >= 0.5:
            raise ValueError("bound_push must be below 0.5.")
        validate_integer(self.memory, "memory", minimum=1)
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
            raise ValueError("Only evaluation.scalarizer can change for interior_point.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class InteriorPointIteration(ConstrainedIteration):
    """One filter search with the accepted endpoint or unchanged design.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    mu : float
        Barrier weight of the search.
    delta_w, delta_c : float
        Final primal and dual diagonal shifts. The dual block uses -delta_c.
    inertia_corrections : tuple of pairs of float
        Successive nonzero (delta_w, delta_c) shifts tried in this iteration.
    primal_step, dual_step : float
        Applied step lengths for primal variables and bound multipliers.
    acceptance : str
        "feasibility" for filter progress, "armijo" for sufficient descent,
        "correction" for an accepted second-order correction, or "rejected".
    restoration : bool
        True while solving the auxiliary feasibility problem.
    kkt : BarrierKkt
        Starting residuals of the problem solved in this iteration.
    linearization : ConstraintLinearization | None
        Original derivatives at the start, or None when omitted.
    """

    mu: float
    delta_w: float
    delta_c: float
    inertia_corrections: tuple[tuple[float, float], ...]
    primal_step: float
    dual_step: float
    acceptance: str
    restoration: bool
    kkt: BarrierKkt
    linearization: ConstraintLinearization | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class InteriorPointResult(ConstrainedOptimizationResult):
    """Result of :func:`interior_point`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    kkt : BarrierKkt | None
        Original problem residuals at the returned design. None when unavailable.
        CONVERGED requires the residual tests, feasibility and verified stationarity.
        INFEASIBLE after restoration indicates an infeasible stationary candidate.
        It gives no proof of infeasibility.
    """

    kkt: BarrierKkt | None = None


def interior_point(
    problem: OptimizationProblem,
    *,
    options: InteriorPointOptions | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
    hessian_function: LagrangianHessian | None = None,
) -> InteriorPointResult:
    """Minimize a smooth objective with a primal-dual filter line search.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous starting design with optional bounds and constraints.
    options : InteriorPointOptions | None
        None uses InteriorPointOptions().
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
    InteriorPointResult
        Last accepted design, witnesses, residuals and retained iterations.

    Raises
    ------
    TypeError, ValueError
        Invalid options, derivative outputs, integer variables or multiple starting designs.
    """
    options = InteriorPointOptions() if options is None else options
    if not isinstance(options, InteriorPointOptions):
        raise TypeError("options must be InteriorPointOptions.")
    if hessian_function is not None and options.hessian != "exact":
        raise ValueError("hessian_function requires hessian='exact'.")
    capped = (
        problem
        if options.max_evaluations is None
        else with_row_cap(problem, options.max_evaluations)
    )
    result = _interior_point(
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


def _residual(observation: _Observation, n: int, restoring: bool) -> FloatArray:
    values = observation.constraints
    m = values.inequality.shape[1]
    residual = np.concatenate(
        (values.inequality[0] + observation.primal[n : n + m], values.equality[0])
    )
    if restoring:
        positive, negative = np.split(observation.primal[n + m :], 2)
        residual += negative - positive
    return residual


def _barrier_objective(
    observation: _Observation, distances: FloatArray, mu: float, anchor: FloatArray | None
) -> float:
    value = observation.value
    if anchor is not None:
        change = observation.primal[: anchor.size] - anchor
        value = float(np.sum(observation.primal[anchor.size :]) + 0.5 * mu * (change @ change))
    return value - mu * float(np.sum(np.log(distances)))


def _acceptable(theta: float, phi: float, entries: list[tuple[float, float]]) -> bool:
    return all(
        theta <= (1 - 1e-5) * violation or phi <= objective - 1e-5 * violation
        for violation, objective in entries
    )


def _filter_search(
    problem: OptimizationProblem,
    evaluator: ObjectiveEvaluator,
    current: _Observation,
    free: BoolArray,
    anchor: FloatArray | None,
    entries: list[tuple[float, float]],
    mu: float,
    rows: FloatArray,
    rhs: FloatArray,
    direction: FloatArray,
    slope: float,
    factors: BunchKaufmanFactorization,
    retain: bool,
) -> tuple[_Observation, float, str]:
    """Backtrack from the fraction-to-boundary step, trying one curvature correction."""
    n = int(free.sum())
    restoring = anchor is not None
    distances = rows @ current.primal - rhs
    theta = float(np.sum(np.abs(_residual(current, n, restoring))))
    phi = _barrier_objective(current, distances, mu, anchor)
    if not np.isfinite([theta, phi, slope]).all():
        raise FloatingPointError("The filter objective, violation or slope is unavailable.")
    tau = barrier_fraction(mu)
    alpha = fraction_to_boundary(distances, rows @ direction, tau)
    correction: FloatArray | None = None
    for attempt in range(48):
        trial = current.primal + alpha * direction
        if correction is not None:
            trial += correction
        gaps = rows @ trial - rhs
        if (
            np.isfinite(trial).all()
            and np.all(gaps > 0)
            and np.all(gaps >= (1 - tau) * distances * (1 - 1e-6))
        ):
            point = current.point.copy()
            point[free] = trial[:n]
            candidate = replace(current, primal=trial)
            if not np.array_equal(point, current.point):
                value, evaluation = _objective_observation(evaluator, point, retain)
                constraints = problem.evaluate_constraints(point)
                candidate = _Observation(point, value, constraints, evaluation, trial)
            residual = _residual(candidate, n, restoring)
            violation = float(np.sum(np.abs(residual)))
            objective = _barrier_objective(candidate, gaps, mu, anchor)
            if np.isfinite([objective, violation, candidate.value]).all():
                # A feasibility step must escape the old filter and improve the current pair.
                switch = (
                    slope < 0 and theta <= 1e-4 and (alpha * -slope) * (-slope) ** 0.1 > theta**2.3
                )
                if _acceptable(violation, objective, entries):
                    armijo = objective <= phi + 1e-4 * alpha * slope + 1e-14 * max(1, abs(phi))
                    improves = violation <= (1 - 1e-5) * theta or objective <= phi - 1e-5 * theta
                    if (switch and armijo) or (not switch and improves):
                        if not switch and theta > 0:
                            entries.append((theta, phi))
                        kind = "armijo" if switch else "feasibility"
                        return candidate, alpha, kind if correction is None else "correction"
                if attempt == 0 and violation > theta and residual.size:
                    evaluator.subproblem_evaluations += 1
                    extra = factors.solve(np.r_[np.zeros(trial.size), -residual])
                    correction = extra[: trial.size]
                    continue
        alpha *= 0.5
        correction = None
    return current, 0.0, "rejected"


def _violation_stationary(
    problem: OptimizationProblem,
    current: _Observation,
    linearization: ConstraintLinearization,
    multipliers: FloatArray,
    tolerance: float,
) -> bool:
    """Check a subgradient of the original violation, excluding restoration proximity."""
    inequality = current.constraints.inequality[0]
    equality = current.constraints.equality[0]
    # The elastic duals select subgradients at the kinks of max(g, 0) and abs(h).
    y = np.clip(multipliers[: inequality.size], 0, 1)
    y = np.where(np.abs(inequality) > tolerance, (inequality > 0).astype(float), y)
    w = np.clip(multipliers[inequality.size :], -1, 1)
    w = np.where(np.abs(equality) > tolerance, np.sign(equality), w)
    gradient = linearization.inequality_jacobian.T @ y + linearization.equality_jacobian.T @ w
    # Compute the projected displacement directly. Subtracting a small gradient
    # from a large coordinate can round the displacement to zero.
    displacement = np.clip(
        -gradient, problem.bounds.lower - current.point, problem.bounds.upper - current.point
    )
    return bool(np.isfinite(gradient).all()) and max_abs(displacement) <= tolerance


@dataclass(slots=True)
class _Curvature:
    matrix: FloatArray
    previous: ConstraintLinearization | None = None
    pairs: list[tuple[FloatArray, FloatArray]] = field(default_factory=list)

    def update(
        self,
        linearization: ConstraintLinearization,
        multipliers: FloatArray,
        free: BoolArray,
        options: InteriorPointOptions,
        restoring: bool,
    ) -> FloatArray:
        """Use the same Lagrange multipliers at both ends of a secant."""
        previous = self.previous
        self.previous = linearization
        if previous is None:
            return self.matrix
        step = (linearization.point - previous.point)[free]
        if not np.any(step):
            return self.matrix
        jacobian_change = np.vstack(
            (
                linearization.inequality_jacobian - previous.inequality_jacobian,
                linearization.equality_jacobian - previous.equality_jacobian,
            )
        )
        change = jacobian_change.T @ multipliers
        if not restoring:
            change += linearization.objective_gradient - previous.objective_gradient
        pair = step, change[free]
        if options.hessian == "lbfgs":
            self.pairs.append(pair)
            self.pairs = self.pairs[-options.memory :]
            self.matrix = np.eye(step.size)
            for s, y in self.pairs:
                self.matrix, _ = damped_bfgs_hessian_update(self.matrix, s, y)
        else:
            self.matrix, _ = damped_bfgs_hessian_update(self.matrix, *pair)
        return self.matrix


@account_evaluations
def _interior_point(
    problem: OptimizationProblem,
    *,
    options: InteriorPointOptions,
    gradient_function: GradientFunction | None,
    jacobian_function: JacobianFunction | None,
    hessian_function: LagrangianHessian | None,
) -> InteriorPointResult:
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
        point = (
            push_inside(start, problem.bounds, options.bound_push)
            if options.max_iterations
            else start
        )
        if not np.array_equal(point, start):
            value, evaluation = _objective_observation(evaluator, point, options.retain_evaluations)
            constraints = problem.evaluate_constraints(point)
            if not np.isfinite(value):
                raise FloatingPointError("The interior starting objective is not finite.")
            current = _Observation(point, value, constraints, evaluation, point[free])

        # Variables are free coordinates, slacks and (in restoration only) elastic pairs.
        m = constraints.inequality.shape[1]
        r = m + constraints.equality.shape[1]
        slacks = np.maximum(-constraints.inequality[0], options.bound_push)
        current.primal = np.r_[current.primal, slacks]
        lower = np.r_[problem.bounds.lower[free], np.zeros(m)]
        upper = np.r_[problem.bounds.upper[free], np.full(m, np.inf)]
        rows, rhs = bound_rows(lower, upper)
        y = np.zeros(r)
        z = np.ones(len(rows))
        mu = options.initial_mu if z.size else 0.0
        floor = min(options.tolerance, options.complementarity_tolerance) * 0.001
        curvature = _Curvature(np.eye(n))
        entries: list[tuple[float, float]] = []
        anchor: FloatArray | None = None
        original_filter: list[tuple[float, float]] = []
        original_mu = mu
        original_theta = 0.0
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
            restoring = anchor is not None
            primal = current.primal
            distances = rows @ primal - rhs
            if not np.isfinite(distances).all() or np.any(distances <= 0):
                raise FloatingPointError("A positive finite bound distance is unavailable.")

            # 1. Linearize in original coordinates, then append slack and elastic columns.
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
            residual = _residual(current, n, restoring)
            jacobian = np.column_stack(
                (
                    np.vstack((derivatives.inequality_jacobian, derivatives.equality_jacobian))[
                        :, free
                    ],
                    np.eye(r, m),
                )
            )
            gradient = np.r_[derivatives.objective_gradient[free], np.zeros(m)]
            if anchor is not None:
                jacobian = np.column_stack((jacobian, -np.eye(r), np.eye(r)))
                gradient = np.r_[mu * (primal[: n + m] - anchor), np.ones(2 * r)]
            dual = gradient + jacobian.T @ y - rows.T @ z
            kkt = barrier_kkt(residual, dual, distances, y, z, mu)
            if not restoring:
                evidence = kkt
                inequality_multipliers = np.maximum(0, y[:m])
                if meets_tolerances(
                    kkt,
                    current.constraints,
                    options.tolerance,
                    options.constraint_tolerance,
                    options.complementarity_tolerance,
                ):
                    status = OptimizationStatus.CONVERGED
                    message = "The scaled KKT error and unscaled residual tests passed."
                    break
            elif (
                kkt.scaled_error <= options.tolerance
                and not current.constraints.feasible()[0]
                and current.constraints.violation(0)[0] > options.constraint_tolerance
                and _violation_stationary(problem, current, derivatives, y, options.tolerance)
            ):
                status = OptimizationStatus.INFEASIBLE
                message = (
                    "Restoration ended at an infeasible stationary candidate. "
                    "This is not a proof of infeasibility."
                )
                break
            if completed >= options.max_iterations:
                break

            # 2. Add the eliminated bound curvature and correct the Newton inertia.
            if options.hessian == "exact":
                full = lagrangian_hessian(
                    problem,
                    evaluator,
                    current.point,
                    current.value,
                    current.constraints,
                    y,
                    options.derivative_policy,
                    hessian_function,
                    include_objective=not restoring,
                )
                hessian = full[np.ix_(free, free)]
            else:
                hessian = curvature.update(derivatives, y, free, options, restoring)
            augmented = np.diag((rows * rows).T @ (z / distances))
            augmented[:n, :n] += hessian
            if restoring:
                augmented[: n + m, : n + m] += mu * np.eye(n + m)
            factors, corrections = factor_kkt(augmented, jacobian, mu)
            delta_w, delta_c = corrections[-1] if corrections else (0.0, 0.0)

            # 3. Reuse these factors for a possible affine probe and the centered step.
            if mu > floor and kkt.barrier_error <= 10 * mu:
                probe = None
                if options.mu_strategy == "adaptive":
                    evaluator.subproblem_evaluations += 1
                    affine = factors.solve(np.r_[-gradient - jacobian.T @ y, -residual])
                    change = rows @ affine[: primal.size]
                    probe = mehrotra_probe(distances, z, change, -z * (1 + change / distances))
                old_mu = mu
                mu = reduce_mu(mu, floor, probe)
                entries.clear()
                if anchor is not None:
                    gradient[: n + m] = mu * (primal[: n + m] - anchor)
                    dual = gradient + jacobian.T @ y - rows.T @ z
                    augmented[: n + m, : n + m] += (mu - old_mu) * np.eye(n + m)
                    factors, updated = factor_kkt(augmented, jacobian, mu)
                    corrections.extend(updated)
                    delta_w, delta_c = updated[-1] if updated else (0.0, 0.0)
                kkt = barrier_kkt(residual, dual, distances, y, z, mu)
            barrier_gradient = gradient - rows.T @ (mu / distances)
            if not np.isfinite(barrier_gradient).all():
                raise FloatingPointError("The barrier gradient is unavailable.")
            evaluator.subproblem_evaluations += 1
            step = factors.solve(np.r_[-barrier_gradient - jacobian.T @ y, -residual])
            direction = step[: primal.size]
            dy = step[primal.size :]
            dz = (mu - z * (rows @ direction)) / distances - z
            beta = fraction_to_boundary(z, dz, barrier_fraction(mu))

            # 4. Search the filter and update duals only after accepting a primal trial.
            candidate, alpha, acceptance = _filter_search(
                problem,
                evaluator,
                current,
                free,
                anchor,
                entries,
                mu,
                rows,
                rhs,
                direction,
                float(barrier_gradient @ direction),
                factors,
                options.retain_evaluations,
            )
            if alpha:
                current = candidate
                evidence = None
                y += alpha * dy
                z += beta * dz
                if np.any(z <= 0) or not np.isfinite(z).all():
                    raise FloatingPointError("A positive finite bound multiplier is unavailable.")
            else:
                beta = 0.0
            completed += 1
            record = InteriorPointIteration(
                iteration=completed,
                point=current.point,
                objective_value=current.value,
                constraints=current.constraints,
                evaluation=current.evaluation,
                mu=mu,
                delta_w=delta_w,
                delta_c=delta_c,
                inertia_corrections=tuple(corrections),
                primal_step=alpha,
                dual_step=beta,
                acceptance=acceptance,
                restoration=restoring,
                kkt=kkt,
                linearization=derivatives if options.retain_derivatives else None,
            )
            history.append(record)
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(record):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break

            # 5. Restore feasibility with positive elastic variables, using the same loop.
            if anchor is not None:
                theta = float(np.sum(np.abs(_residual(current, n, False))))
                original_rows, original_rhs = bound_rows(lower, upper)
                gaps = original_rows @ current.primal[: n + m] - original_rhs
                phi = _barrier_objective(current, gaps, original_mu, None)
                if theta <= 0.9 * original_theta and _acceptable(theta, phi, original_filter):
                    anchor = None
                    current.primal = current.primal[: n + m]
                    rows, rhs = original_rows, original_rhs
                    entries, mu = original_filter, original_mu
                    y, z = np.zeros(r), np.ones(len(rows))
                    curvature = _Curvature(np.eye(n))
                    continue
            if not alpha:
                if restoring or max_abs(residual) <= options.constraint_tolerance:
                    status = OptimizationStatus.STALLED
                    message = "The filter found no acceptable step."
                    break
                original_filter, original_mu = entries, mu
                original_theta = float(np.sum(np.abs(residual)))
                entries = []
                anchor = primal.copy()
                mu = options.initial_mu
                current.primal = np.r_[
                    primal, np.maximum(residual, 0) + mu, np.maximum(-residual, 0) + mu
                ]
                rows, rhs = bound_rows(
                    np.r_[lower, np.zeros(2 * r)], np.r_[upper, np.full(2 * r, np.inf)]
                )
                y, z = np.zeros(r), np.ones(len(rows))
                curvature = _Curvature(np.eye(n))
                evidence = None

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
    return InteriorPointResult(
        **{item.name: getattr(result, item.name) for item in fields(result) if item.init},
        kkt=evidence,
    )
