# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Trust-region sequential quadratic programming (SQP) with a filter.

At each design x, a quadratic program (QP) minimizes the model change
``g @ d + d @ B @ d / 2``. Here g is the objective gradient and B models the
Lagrangian Hessian. The step d must satisfy the linearized inequalities and
equalities. The design bounds and the infinity-norm trust region together
give box bounds on d. A Powell-damped Broyden-Fletcher-Goldfarb-Shanno
(BFGS) update uses the QP multipliers at both ends of each accepted step.
This preserves positive curvature for the convex QP solver.

Filter and restoration
----------------------
The filter stores pairs (h, f). Here h sums positive inequality residuals
and absolute equality residuals, and f is the objective. Against each stored
pair and the current pair, a trial must reduce h by a fraction or decrease
f by a margin proportional to the trial violation. A positive predicted
reduction makes this an f-type step. It also needs a sufficient ratio of
actual to predicted objective reduction. Otherwise the step is h-type.
An accepted h-type step adds the old pair and removes pairs it dominates.
Rejection keeps the design and halves the radius.

A small trust region or conflicting linearizations can make the QP infeasible.
Restoration then gives each constraint a nonnegative allowance. It minimizes
their sum plus a quadratic cost for moving. The trial must reduce the actual
violation and pass the filter. Restoration repeats while the ordinary QP
remains infeasible. A stationary linearized violation can prevent recovery
even when feasible designs exist elsewhere.

Evidence and limits
-------------------
The Karush-Kuhn-Tucker (KKT) tests use the original residuals and gradients
at x. Only physical design bounds contribute bound multipliers. A separate
linear program checks for feasible descent as described in
:mod:`designoptpy.point.methods.constrained`. These local checks assume
smooth, deterministic functions and accurate derivatives. They cannot
establish a minimum or rule out other solutions.

References
----------
Fletcher and Leyffer (2002), Nonlinear programming without a penalty function.
Fletcher, Gould, Leyffer, Toint and Waechter (2002), Global convergence of
a trust-region SQP-filter algorithm for general nonlinear programming.
Fletcher, Leyffer and Toint (2006), A brief history of filter methods,
Algorithm 1, https://optimization-online.org/wp-content/uploads/2006/10/1489.pdf.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import NonlinearConstraints, OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0] - 2)**2, [0.0], [-3.0], [3.0],
...     constraints=NonlinearConstraints(inequality=lambda x: x[:, 0] - 1),
... )
>>> result = filter_sqp(problem)
>>> result.success and np.allclose(result.point, [1.0])
True
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Literal

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.differentiation import DerivativePolicy, damped_bfgs_hessian_update
from designoptpy.point.methods._gradient import (
    GradientFunction,
    _budget_message,
    _gradient,
    _single_initial_point,
)
from designoptpy.point.methods.active_set import (
    ActiveSetOptions,
    QuadraticProgrammingResult,
    solve_quadratic_program,
)
from designoptpy.point.methods.constrained import (
    JacobianFunction,
    StationarityOptions,
    _constrained_result,
    _objective_evaluator,
    _objective_observation,
)
from designoptpy.point.methods.gradient_projection import _constraint_derivatives
from designoptpy.point.problem import (
    Bounds,
    ConstraintValues,
    OptimizationProblem,
    _normalize_real_fields,
)
from designoptpy.point.program_models import QuadraticProgram
from designoptpy.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    ConstraintLinearization,
    EvaluationBudgetExceededError,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class FilterSqpOptions(ImmutableArrayRecord):
    """Options for :func:`filter_sqp`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    max_iterations : int, default=200
        Maximum trial steps, including rejected and restoration trials. At least zero.
    max_evaluations : int | None, default=None
        Positive cap on objective and nonlinear constraint rows. None uses the problem budget.
    tolerance : float, default=1e-6
        Positive finite absolute limit for each Karush-Kuhn-Tucker residual.
        The constraint source tolerances must also hold.
    initial_radius : float, default=1.0
        Positive finite initial infinity-norm step limit.
    minimum_radius : float, default=1e-12
        Positive finite smallest permitted radius, at most initial_radius.
    maximum_radius : float, default=1e6
        Finite upper limit for radius growth, at least initial_radius.
    violation_reduction : float, default=1e-5
        Required fractional decrease of violation, strictly between zero and one.
    objective_margin : float, default=1e-5
        Required objective decrease per unit of trial violation when the violation
        test fails. Strictly between zero and one.
    sigma : float, default=0.1
        Minimum objective reduction ratio for f-type steps, strictly between zero and one.
    derivative_policy : DerivativePolicy, default=DerivativePolicy()
        Finite-difference controls. The final linear program uses three-point stencils.
    stationarity : StationarityOptions, default=StationarityOptions(simplex_tolerance=1e-11)
        Options for the required independent stationarity check. A tighter pivot
        tolerance helps the linear program resolve differently scaled rows.
    quadratic_program_options : ActiveSetOptions, default=ActiveSetOptions()
        Controls for the step and restoration subproblems.
    history_stride : int, default=1
        Keep the first, latest and every nth trial. At least one.
    history_limit : int | None, default=None
        Maximum retained records, at least zero. None keeps all selected records.
    retain_evaluations : bool, default=True
        Keep the objective decomposition at the accepted designs.
    retain_derivatives : bool, default=True
        Keep the linearization at the start of each trial.
    stop_callback : StopCallback | None, default=None
        Receives every completed trial, even with no retained history.
        A true return stops the run.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or lies outside its domain.
    """

    max_iterations: int = 200
    max_evaluations: int | None = None
    tolerance: float = 1e-6
    initial_radius: float = 1.0
    minimum_radius: float = 1e-12
    maximum_radius: float = 1e6
    violation_reduction: float = 1e-5
    objective_margin: float = 1e-5
    sigma: float = 0.1
    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)
    stationarity: StationarityOptions = field(
        default_factory=lambda: StationarityOptions(simplex_tolerance=1e-11)
    )
    quadratic_program_options: ActiveSetOptions = field(default_factory=ActiveSetOptions)
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = True
    retain_derivatives: bool = True
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check types and numerical domains before evaluating the problem."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.max_evaluations is not None:
            validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        for name in ("tolerance", "initial_radius", "minimum_radius", "maximum_radius"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not self.minimum_radius <= self.initial_radius <= self.maximum_radius:
            raise ValueError("Require minimum_radius <= initial_radius <= maximum_radius.")
        for name in ("violation_reduction", "objective_margin", "sigma"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} must be strictly between zero and one.")
        for name in ("retain_evaluations", "retain_derivatives"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy.")
        if not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions.")
        if not isinstance(self.quadratic_program_options, ActiveSetOptions):
            raise TypeError("quadratic_program_options must be ActiveSetOptions.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FilterSqpKkt(ImmutableArrayRecord):
    """Karush-Kuhn-Tucker residuals at the current design using step model multipliers.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    primal_residual : float
        Largest raw constraint violation. The design stays inside its bounds.
    stationarity_residual : float
        Infinity norm of the Lagrangian gradient, including design bounds.
    dual_residual : float
        Largest negative part of an inequality or bound multiplier.
    complementarity_residual : float
        Largest absolute product of a multiplier and its inequality or bound residual.
    inequality_multipliers, equality_multipliers : FloatArray
        One multiplier per corresponding constraint column. Equality multipliers are free.
    lower_multipliers, upper_multipliers : FloatArray
        Multipliers for lower - x and x - upper, one per variable.
    """

    primal_residual: float
    stationarity_residual: float
    dual_residual: float
    complementarity_residual: float
    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    lower_multipliers: FloatArray
    upper_multipliers: FloatArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FilterSqpIteration(ConstrainedIteration):
    """One filter trial and the design kept after it.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    starting_point, trial_point : FloatArray
        Designs before the trial and at the proposed endpoint, shape (n_variables,).
    trial_objective, trial_violation : float
        Trial objective and sum of raw constraint violations.
    radius : float
        Infinity-norm limit used for this trial.
    step_type : {"f", "h", "restoration"}
        Objective, filter or restoration trial.
    predicted_reduction : float | None
        Model decrease for the proposed step. None during restoration.
    reduction_ratio : float | None
        Actual objective decrease divided by the prediction for f-type trials.
        None for other trials or an unrepresentable ratio.
    accepted : bool
        True when the trial replaced the current design.
    filter_size : int
        Number of retained pairs after this trial.
    restoration_count : int
        Cumulative number of restoration subproblems.
    linearization : ConstraintLinearization | None
        Derivatives at the starting design if retained.
    kkt : FilterSqpKkt | None
        First-order evidence at the starting design. None during restoration.
    """

    starting_point: FloatArray
    trial_point: FloatArray
    trial_objective: float
    trial_violation: float
    radius: float
    step_type: Literal["f", "h", "restoration"]
    predicted_reduction: float | None
    reduction_ratio: float | None
    accepted: bool
    filter_size: int
    restoration_count: int
    linearization: ConstraintLinearization | None
    kkt: FilterSqpKkt | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FilterSqpResult(ConstrainedOptimizationResult):
    """Result of :func:`filter_sqp` with its final filter and first-order evidence.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    CONVERGED requires feasibility, the native Karush-Kuhn-Tucker tests and
    independent stationarity verification. STALLED means verification failed.
    NO_FEASIBLE_STEP means the step vanished or the radius fell below its limit.
    NUMERICAL_ERROR includes an unsuccessful subproblem solve.

    Attributes
    ----------
    filter_entries : tuple of (float, float)
        Surviving (total violation, objective) pairs in insertion order.
    restoration_count : int
        Number of restoration subproblems attempted.
    kkt : FilterSqpKkt | None
        Native evidence at the returned design. None without a solved step model there.
    """

    filter_entries: tuple[tuple[float, float], ...]
    restoration_count: int
    kkt: FilterSqpKkt | None


def _kkt(
    model: ConstraintLinearization,
    values: ConstraintValues,
    bounds: Bounds,
    radius: float,
    qp: QuadraticProgrammingResult,
    scale: float,
) -> FilterSqpKkt:
    """Discard multipliers of artificial trust faces before testing the original problem."""
    n = model.point.size
    lower_gap = model.point - bounds.lower
    upper_gap = bounds.upper - model.point
    multipliers = qp.inequality_multipliers * scale
    inequality = multipliers[: -2 * n]
    equality = qp.equality_multipliers * scale
    lower = np.where(lower_gap <= radius, multipliers[-n:], 0.0)
    upper = np.where(upper_gap <= radius, multipliers[-2 * n : -n], 0.0)
    gradient = (
        model.objective_gradient
        + model.inequality_jacobian.T @ inequality
        + model.equality_jacobian.T @ equality
        + upper
        - lower
    )
    products = np.concatenate(
        (
            inequality * values.inequality[0],
            lower * np.where(np.isfinite(lower_gap), lower_gap, 0.0),
            upper * np.where(np.isfinite(upper_gap), upper_gap, 0.0),
        )
    )
    return FilterSqpKkt(
        primal_residual=float(values.violation()[0]),
        stationarity_residual=float(np.max(np.abs(gradient))),
        dual_residual=float(np.max(-np.concatenate((inequality, lower, upper)), initial=0.0)),
        complementarity_residual=float(np.max(np.abs(products))),
        inequality_multipliers=inequality,
        equality_multipliers=equality,
        lower_multipliers=lower,
        upper_multipliers=upper,
    )


def _restore(
    model: ConstraintLinearization,
    values: ConstraintValues,
    bounds: Bounds,
    radius: float,
    options: ActiveSetOptions,
) -> QuadraticProgrammingResult:
    """Minimize the linearized violation plus a proximity term inside the step box."""
    c, h = values.inequality[0], values.equality[0]
    n = model.point.size
    # The same allowance bounds both signs of an equality residual.
    allowances = np.concatenate((np.maximum(c, 0.0), np.abs(h)))
    rows = np.vstack((model.inequality_jacobian, model.equality_jacobian, -model.equality_jacobian))
    identity = np.eye(allowances.size)
    relaxation = np.vstack((identity, identity[c.size :]))
    # Limit the movement cost to a fraction of the current violation across the box.
    # A fixed penalty can swamp small residuals with small derivatives.
    total = float(np.sum(allowances))
    penalty = min(1.0, 0.1 * total / n / radius) / radius
    program = QuadraticProgram(
        quadratic=np.diag(np.concatenate((np.full(n, 0.5 * penalty), np.zeros_like(allowances)))),
        linear=np.concatenate((np.zeros(n), np.ones_like(allowances))),
        constant=0.0,
        bounds=Bounds(
            np.concatenate((bounds.lower, np.zeros_like(allowances))),
            np.concatenate((bounds.upper, np.full_like(allowances, np.inf))),
        ),
        inequality_matrix=np.hstack((rows, -relaxation)),
        inequality_rhs=np.concatenate((-c, -h, h)),
    )
    return solve_quadratic_program(
        program, np.concatenate((np.zeros(n), allowances)), options=options
    )


def filter_sqp(
    problem: OptimizationProblem,
    *,
    options: FilterSqpOptions | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
) -> FilterSqpResult:
    """Minimize a smooth objective with trust-region sequential quadratic programming.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous initial design. Infinite bounds and infeasible starts are allowed.
    options : FilterSqpOptions | None
        None uses FilterSqpOptions().
    gradient_function : GradientFunction | None
        Objective gradient callback (objective, point) returning one value per variable.
        None uses finite differences.
    jacobian_function : JacobianFunction | None
        Callback (problem, point) returning the inequality and equality Jacobians,
        one row per residual. None uses exact linear rows and finite differences.

    Returns
    -------
    FilterSqpResult
        Last accepted design, filter entries, trial history and termination evidence.

    Raises
    ------
    TypeError
        The options or derivative callbacks have incompatible types.
    ValueError
        The initial design has multiple rows, the variables include integers,
        or a callback violates its output contract.
    """
    options = FilterSqpOptions() if options is None else options
    if not isinstance(options, FilterSqpOptions):
        raise TypeError("options must be FilterSqpOptions.")
    for name, callback in (
        ("gradient_function", gradient_function),
        ("jacobian_function", jacobian_function),
    ):
        if callback is not None and not callable(callback):
            raise TypeError(f"{name} must be callable.")
    capped = (
        problem
        if options.max_evaluations is None
        else with_row_cap(problem, options.max_evaluations)
    )
    result = _filter_sqp(
        capped,
        options=options,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
    )
    return replace(result, problem=problem) if capped is not problem else result


@account_evaluations
def _filter_sqp(
    problem: OptimizationProblem,
    *,
    options: FilterSqpOptions,
    gradient_function: GradientFunction | None,
    jacobian_function: JacobianFunction | None,
) -> FilterSqpResult:
    """Run :func:`filter_sqp` under the effective callback budget."""
    point = _single_initial_point(problem)
    evaluator = _objective_evaluator(problem)
    policy = options.derivative_policy
    initial_value = value = float("nan")
    values: ConstraintValues | None = None
    initial_gradient: FloatArray | None = None
    model: ConstraintLinearization | None = None
    secant: tuple[ConstraintLinearization, FilterSqpKkt] | None = None
    kkt: FilterSqpKkt | None = None
    curvature = np.eye(point.size)
    entries: list[tuple[float, float]] = []
    history: list[ConstrainedIteration] = []
    iteration = restorations = 0
    radius = options.initial_radius
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum trial count reached."

    try:
        initial_value, observation = _objective_observation(
            evaluator, point, options.retain_evaluations
        )
        value = initial_value
        values = problem.evaluate_constraints(point)
        while True:
            violation = float(values.total_violation()[0])
            if not np.isfinite(value):
                status = OptimizationStatus.NO_FINITE_CANDIDATE
                message = "The objective at the current design is not finite."
                break
            if not np.isfinite(violation):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The total constraint violation exceeds finite precision."
                break

            # Rejected trials change the box only. Reuse the same local model.
            if model is None:
                gradient, _ = _gradient(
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
                )
                evaluator.gradient_evaluations += 1
                if initial_gradient is None:
                    initial_gradient = gradient.copy()
                inequality, equality = _constraint_derivatives(
                    problem, point, values, jacobian_function, policy
                )
                model = ConstraintLinearization(
                    point=point,
                    objective_gradient=gradient,
                    inequality_jacobian=inequality,
                    equality_jacobian=equality,
                )
                if secant is not None:
                    old, weights = secant
                    # Both gradients use the same multipliers, including for nonlinear rows.
                    change = (
                        model.objective_gradient
                        - old.objective_gradient
                        + (model.inequality_jacobian - old.inequality_jacobian).T
                        @ weights.inequality_multipliers
                        + (model.equality_jacobian - old.equality_jacobian).T
                        @ weights.equality_multipliers
                    )
                    try:
                        curvature, _ = damped_bfgs_hessian_update(
                            curvature, point - old.point, change
                        )
                    except FloatingPointError:
                        status = OptimizationStatus.NUMERICAL_ERROR
                        message = "The curvature update exceeded finite precision."
                        break

            # The box enforces both the trust region and the original design bounds.
            box = Bounds(
                np.maximum(problem.bounds.lower - point, -radius),
                np.minimum(problem.bounds.upper - point, radius),
            )
            # Use units of possible first-order model change across the box.
            scale = max(1.0, float(np.sum(np.abs(model.objective_gradient))) * radius)
            if not np.isfinite(scale):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The model scale exceeds finite precision."
                break
            program = QuadraticProgram(
                quadratic=0.5 * curvature / scale,
                linear=model.objective_gradient / scale,
                constant=0.0,
                bounds=box,
                inequality_matrix=model.inequality_jacobian,
                inequality_rhs=-values.inequality[0],
                equality_matrix=model.equality_jacobian,
                equality_rhs=-values.equality[0],
            )
            # A zero step can pass the scaled QP feasibility test while the original
            # residuals still fail. Start from a least-squares normal correction.
            active = values.inequality[0] >= -options.tolerance
            rows = np.vstack((model.inequality_jacobian[active], model.equality_jacobian))
            rhs = -np.concatenate((values.inequality[0, active], values.equality[0]))
            start_step = np.zeros(point.size)
            if np.any(rhs):
                try:
                    start_step = np.linalg.lstsq(rows, rhs, rcond=None)[0]
                except np.linalg.LinAlgError:
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "The normal correction failed to factor the constraint rows."
                    break
            evaluator.subproblem_evaluations += 1
            qp = solve_quadratic_program(
                program, start_step, options=options.quadratic_program_options
            )
            restoring = qp.status is OptimizationStatus.INFEASIBLE
            kkt = None
            if qp.success:
                kkt = _kkt(model, values, problem.bounds, radius, qp, scale)
                errors = (
                    kkt.primal_residual,
                    kkt.stationarity_residual,
                    kkt.dual_residual,
                    kkt.complementarity_residual,
                )
                if not np.all(np.isfinite(errors)):
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "The optimality residuals exceed finite precision."
                    break
                if values.feasible()[0] and max(errors) <= options.tolerance:
                    status = OptimizationStatus.CONVERGED
                    message = "The Karush-Kuhn-Tucker residuals meet their tolerances."
                    break
            if iteration == options.max_iterations:
                break
            if restoring:
                restorations += 1
                evaluator.subproblem_evaluations += 1
                qp = _restore(model, values, box, radius, options.quadratic_program_options)
            if not qp.success:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = f"Step computation failed ({qp.status.value}). {qp.message}"
                break

            # Test the displacement the model can actually represent inside its bounds.
            trial = problem.bounds.clip(point + box.clip(qp.point[: point.size])[0])[0]
            step = trial - point
            if not np.any(step):
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = (
                    "Restoration found no direction to reduce the linearized violation."
                    if restoring
                    else "The step vanished before the optimality tests passed."
                )
                break
            trial_value, trial_observation = _objective_observation(
                evaluator, trial, options.retain_evaluations
            )
            trial_values = problem.evaluate_constraints(trial)
            trial_violation = float(trial_values.total_violation()[0])
            accepted = bool(np.isfinite(trial_value) and np.isfinite(trial_violation))
            for h, f in [*entries, (violation, value)]:
                if not (
                    trial_violation <= (1.0 - options.violation_reduction) * h
                    or trial_value <= f - options.objective_margin * trial_violation
                ):
                    accepted = False
                    break

            step_type: Literal["f", "h", "restoration"]
            prediction: float | None = None
            ratio: float | None = None
            if restoring:
                step_type = "restoration"
                accepted = accepted and trial_violation < violation
            else:
                prediction = -float(model.objective_gradient @ step + 0.5 * step @ curvature @ step)
                if not np.isfinite(prediction):
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "The predicted reduction exceeds finite precision."
                    break
                if prediction > 0.0:
                    step_type = "f"
                    actual_ratio = (value - trial_value) / prediction
                    ratio = actual_ratio if np.isfinite(actual_ratio) else None
                    accepted = accepted and ratio is not None and ratio >= options.sigma
                else:
                    step_type = "h"

            start, trial_radius = point, radius
            if accepted:
                if step_type != "f":
                    entries = [(h, f) for h, f in entries if h < violation or f < value]
                    entries.append((violation, value))
                if np.max(np.abs(step)) >= 0.9 * radius and (ratio is None or ratio >= 0.75):
                    radius = min(options.maximum_radius, 2.0 * radius)
                secant = (model, kkt) if kkt is not None else None
                point, value, observation, values = (
                    trial,
                    trial_value,
                    trial_observation,
                    trial_values,
                )
            else:
                radius *= 0.5

            iteration += 1
            record = FilterSqpIteration(
                iteration=iteration,
                starting_point=start,
                point=point,
                objective_value=value,
                evaluation=observation,
                constraints=values,
                trial_point=trial,
                trial_objective=trial_value,
                trial_violation=trial_violation,
                radius=trial_radius,
                step_type=step_type,
                predicted_reduction=prediction,
                reduction_ratio=ratio,
                accepted=accepted,
                filter_size=len(entries),
                restoration_count=restorations,
                linearization=model if options.retain_derivatives else None,
                kkt=kkt,
            )
            history.append(record)
            _retain_history(history, options.history_stride, options.history_limit)
            if accepted:
                model = kkt = None
            if options.stop_callback is not None and options.stop_callback(record):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if radius < options.minimum_radius:
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = "The filter rejected the trial at the smallest permitted radius."
                break
    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)

    result = _constrained_result(
        problem,
        point,
        value,
        initial_value,
        values,
        history,
        status,
        message,
        evaluator,
        n_iterations=iteration,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
        derivative_policy=policy,
        stationarity=options.stationarity,
        initial_gradient=initial_gradient,
        known_derivatives=None
        if model is None
        else (
            model.point,
            model.objective_gradient,
            model.inequality_jacobian,
            model.equality_jacobian,
        ),
    )
    return FilterSqpResult(
        **{item.name: getattr(result, item.name) for item in fields(result) if item.init},
        filter_entries=tuple(entries),
        restoration_count=restorations,
        kkt=kkt,
    )
