# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Generalized reduced gradient (GRG) for smooth, bounded nonlinear programs.

Write each inequality g(x) <= 0 as g(x) + s = 0 with slack s >= 0.
The combined Jacobian J must have independent rows on the movable coordinates.
A nonsingular set of basic columns B lets the other coordinates N vary locally.
Implicit differentiation gives the tangent matrix Z, with Z_N = I and
Z_B = -solve(J_B, J_N). The reduced gradient r = Z.T @ grad(f) includes
the cost of moving the basic variables to maintain feasibility.

At a lower bound a nonnegative component of r permits no descent in that
coordinate. At an upper bound the sign reverses. The remaining coordinates
are superbasic. The Broyden-Fletcher-Goldfarb-Shanno (BFGS) update estimates
the inverse Hessian in these coordinates. A change of basis or superbasic
set restarts the estimate because the secant pairs use the old coordinates.
The initial metric scales each superbasic slack by its augmented Jacobian
row norm on movable columns. This accounts for the units of the residuals.

A tangent step preserves only the linearized constraints. Newton corrections
of basic variables restore the actual equations before the objective test.
A bound can block a correction. The method then tries another basis.
An infeasible start needs restoration before the first descent step.

A small projected reduced gradient triggers the independent linear program
of :mod:`designoptpy.point.methods.constrained`. Both checks use local
derivatives. They cannot prove a minimum. Near singular constraints or
a degenerate corner, the method can fail to find a usable basis or step.

References
----------
J. Abadie and J. Carpentier (1969), Generalization of the Wolfe reduced
gradient method to the case of nonlinear constraints.
L. S. Lasdon, A. D. Waren, A. Jain and M. Ratner (1978), Design and
testing of a generalized reduced gradient code for nonlinear programming.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point.benchmarks import hock_schittkowski
>>> case = hock_schittkowski(6)
>>> result = generalized_reduced_gradient(case.problem)
>>> result.success and np.allclose(result.point, case.design, atol=1e-5)
True
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.differentiation import DerivativePolicy, bfgs_inverse_update
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods._gradient import (
    GradientFunction,
    _budget_message,
    _gradient,
    _single_initial_point,
)
from designoptpy.point.methods._reduced_basis import select_basis
from designoptpy.point.methods.constrained import (
    JacobianFunction,
    StationarityOptions,
    _constrained_result,
    _objective_observation,
)
from designoptpy.point.methods.gradient_projection import _constraint_derivatives
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _normalize_real_fields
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
class GeneralizedReducedGradientOptions(ImmutableArrayRecord):
    """Controls for :func:`generalized_reduced_gradient`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    tolerance : float, default=1e-6
        Positive finite tolerance on the projected reduced gradient infinity norm.
    newton_tolerance : float, default=1e-10
        Nonnegative finite absolute tolerance on each equation including slacks.
        The original constraint tolerances must also hold.
    initial_step : float, default=1.0
        Positive finite trial length before the limit from the bounds.
    max_backtracks : int, default=40
        Nonnegative limit on step halvings per line search.
    max_restorations : int, default=20
        Nonnegative Newton iteration limit per trial or infeasible start.
        Tradeoff: a smaller limit can reject useful steps on curved surfaces.
    max_iterations : int, default=200
        Nonnegative iteration limit including initial restoration and the final check.
    max_evaluations : int | None, default=None
        Positive cap on objective and nonlinear constraint rows together.
        None uses only the problem budget. The tighter limit applies.
    derivative_policy : DerivativePolicy, default=DerivativePolicy()
        Finite-difference controls when analytic callbacks are absent.
    stationarity : StationarityOptions, default=StationarityOptions()
        Mandatory verification controls.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Only the scalarizer can change. GRG handles constraints directly.
    history_stride : int, default=1
        Positive spacing of retained iterations. The first and newest also stay.
    history_limit : int | None, default=None
        Nonnegative cap on newest records. None keeps all selected records.
    retain_evaluations : bool, default=True
        Keep the objective decomposition at each accepted design.
    retain_derivatives : bool, default=True
        Keep the linearization at the start of each search.
    stop_callback : StopCallback | None, default=None
        Receives every completed record even when history is disabled.
        True stops before a convergence claim.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type, value or combination.
    """

    tolerance: float = 1e-6
    newton_tolerance: float = 1e-10
    initial_step: float = 1.0
    max_backtracks: int = 40
    max_restorations: int = 20
    max_iterations: int = 200
    max_evaluations: int | None = None
    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)
    stationarity: StationarityOptions = field(default_factory=StationarityOptions)
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = True
    retain_derivatives: bool = True
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check numerical domains and types before evaluating any model."""
        _normalize_real_fields(self)
        for name in ("tolerance", "initial_step"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not np.isfinite(self.newton_tolerance) or self.newton_tolerance < 0:
            raise ValueError("newton_tolerance must be finite and nonnegative.")
        for name in ("max_iterations", "max_backtracks", "max_restorations"):
            validate_integer(getattr(self, name), name, minimum=0)
        if self.max_evaluations is not None:
            validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        for name in ("retain_evaluations", "retain_derivatives"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        for name, kind in (
            ("stationarity", StationarityOptions),
            ("derivative_policy", DerivativePolicy),
            ("evaluation", EvaluationOptions),
        ):
            if not isinstance(getattr(self, name), kind):
                raise TypeError(f"{name} must be {kind.__name__}.")
        if self.evaluation != EvaluationOptions(scalarizer=self.evaluation.scalarizer):
            raise ValueError("Only evaluation.scalarizer can change for GRG.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GeneralizedReducedGradientIteration(ConstrainedIteration):
    """One restoration, reduced search or stationarity candidate.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    basic, superbasic : IntArray
        Zero-based indices for the search. Slack indices follow design indices
        in inequality order. Empty on initial restoration or a fixed design.
    slacks : FloatArray
        Nonnegative slacks after the step, one per inequality.
    reduced_gradient_norm : float | None
        Infinity norm after projection, before the step. None on initial restoration.
    newton_iterations : int
        Newton corrections attempted across all trials.
    basis_changes : int
        Changes of basic columns, including exchanges during trial restorations.
    step_length : float
        Accepted multiple of the tangent direction before correction.
        Zero for initial restoration or an unchanged design.
    linearization : ConstraintLinearization | None
        Derivatives before the search. None if omitted or no search was needed.
    """

    basic: IntArray
    superbasic: IntArray
    slacks: FloatArray
    reduced_gradient_norm: float | None
    newton_iterations: int
    basis_changes: int
    step_length: float
    linearization: ConstraintLinearization | None


@dataclass(slots=True)
class _Work:
    """Count all Newton trials, including rejected trials."""

    corrections: int = 0
    exchanges: int = 0


def _augmented(inequality: FloatArray, equality: FloatArray) -> FloatArray:
    """Append one slack column to each inequality row."""
    m = len(inequality)
    return np.block([[inequality, np.eye(m)], [equality, np.zeros((len(equality), m))]])


def _errors(values: ConstraintValues, state: FloatArray, n: int) -> FloatArray:
    """Return equation residuals in the row order of the augmented Jacobian."""
    return np.concatenate((values.inequality[0] + state[n:], values.equality[0]))


def _restore(
    problem: OptimizationProblem,
    state: FloatArray,
    values: ConstraintValues,
    lower: FloatArray,
    upper: FloatArray,
    basic: IntArray,
    callback: JacobianFunction | None,
    options: GeneralizedReducedGradientOptions,
    work: _Work,
) -> tuple[FloatArray, ConstraintValues] | None:
    """Restore the equations by changing only basic variables at each Newton step."""
    n = problem.bounds.lower.size
    remaining = options.max_restorations
    recovering_start = not basic.size
    while True:
        errors = _errors(values, state, n)
        norm = np.max(np.abs(errors), initial=0.0)
        if norm <= options.newton_tolerance and values.feasible()[0]:
            return state, values
        if remaining == 0:
            return None
        jacobian = _augmented(
            *_constraint_derivatives(
                problem, state[:n], values, callback, options.derivative_policy
            )
        )
        interior = (state > lower) & (state < upper)
        preferred = interior.copy()
        if recovering_start and np.any(interior[n:]):
            # An inactive inequality can absorb changes in its slack alone.
            preferred[:n] = False
        elif not recovering_start and np.all(interior[basic]):
            preferred[:] = False
            preferred[basic] = True
        # A failed Newton direction can reflect a poor choice of local coordinates.
        # Try a different set of basic columns before rejecting the trial.
        for retry in (False, True):
            try:
                basis = select_basis(jacobian, lower < upper, preferred=preferred)
                if basic.size and not np.array_equal(basic, basis.basic):
                    work.exchanges += 1
                basic = basis.basic
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    correction = basis.solve(-errors)
                if not np.all(np.isfinite(correction)):
                    return None
            except (FloatingPointError, np.linalg.LinAlgError):
                return None
            remaining -= 1
            work.corrections += 1
            improved = False
            fraction = 1.0
            # Try a new basis before repeatedly damping a poor Newton direction.
            # Allow the full search if there are no other columns or this is the retry.
            backtracks = options.max_backtracks
            if not retry and remaining and basis.independent.size:
                backtracks = min(backtracks, 5)
            for _ in range(backtracks + 1):
                trial = state.copy()
                with np.errstate(over="ignore"):
                    trial[basic] = np.clip(
                        state[basic] + fraction * correction, lower[basic], upper[basic]
                    )
                if np.array_equal(trial, state):
                    break
                if np.all(np.isfinite(trial)):
                    residuals = (
                        values
                        if np.array_equal(trial[:n], state[:n])
                        else problem.evaluate_constraints(trial[:n])
                    )
                    if recovering_start:
                        trial[n:] = np.maximum(0.0, -residuals.inequality[0])
                    if np.max(np.abs(_errors(residuals, trial, n)), initial=0.0) < norm:
                        state, values = trial, residuals
                        improved = True
                        break
                fraction *= 0.5
            if improved:
                break
            if not remaining or not basis.independent.size:
                return None
            preferred = interior.copy()
            preferred[basic] = False
            if not np.any(preferred):
                preferred = lower < upper
                preferred[basic] = False
        else:
            return None


@dataclass(slots=True)
class _ReducedStep:
    """One local coordinate system and the secant data for its next update."""

    basic: IntArray
    superbasic: IntArray
    coordinates: FloatArray
    gradient: FloatArray
    inverse: FloatArray
    direction: FloatArray
    norm: float


def _reduced_step(
    jacobian: FloatArray,
    gradient: FloatArray,
    state: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    previous: _ReducedStep | None,
    work: _Work,
) -> _ReducedStep | None:
    """Choose a basis and compute a feasible tangent descent direction."""
    preferred = (state > lower) & (state < upper)
    last = None if previous is None else previous.basic
    tried: set[tuple[int, ...]] = set()
    for _ in range(state.size + 1):
        basis = select_basis(jacobian, lower < upper, preferred=preferred)
        basic, independent = basis.basic, basis.independent
        key = tuple(int(i) for i in basic)
        if key in tried:
            return None
        tried.add(key)
        if last is not None and not np.array_equal(last, basic):
            work.exchanges += 1
        last = basic

        # Slack costs are zero. Z.T @ grad(f) includes the dependent design changes.
        tangent = basis.tangent
        reduced = tangent[: gradient.size].T @ gradient
        if not np.all(np.isfinite(reduced)):
            raise np.linalg.LinAlgError("The reduced gradient is not finite.")
        free = ~(
            ((state[independent] == lower[independent]) & (reduced >= 0))
            | ((state[independent] == upper[independent]) & (reduced <= 0))
        )
        superbasic = independent[free]
        r = reduced[free]
        norm = float(np.max(np.abs(r), initial=0.0))
        coordinates = state[superbasic]
        if (
            previous is not None
            and np.array_equal(previous.basic, basic)
            and np.array_equal(previous.superbasic, superbasic)
            and r.size
        ):
            inverse, _ = bfgs_inverse_update(
                previous.inverse, coordinates - previous.coordinates, r - previous.gradient
            )
        else:
            inverse = np.eye(r.size)
            # Scaling a coordinate by the row norm scales the corresponding
            # inverse Hessian diagonal by its square, 1 + ||grad g_i||².
            slack = np.flatnonzero(superbasic >= gradient.size)
            rows = superbasic[slack] - gradient.size
            movable_rows = jacobian[np.ix_(rows, lower < upper)]
            inverse[slack, slack] = np.sum(movable_rows**2, axis=1)

        # An inverse Hessian can mix coordinates and point out of a newly active bound.
        step = -(inverse @ r)
        if np.any(
            ((coordinates == lower[superbasic]) & (step < 0))
            | ((coordinates == upper[superbasic]) & (step > 0))
        ):
            step = -r
        direction = tangent[:, free] @ step
        if not np.all(np.isfinite(direction)):
            raise np.linalg.LinAlgError("The tangent direction is not finite.")
        blocked = ((state == lower) & (direction < 0)) | ((state == upper) & (direction > 0))
        if not np.any(blocked):
            return _ReducedStep(basic, superbasic, coordinates, r, inverse, direction, norm)
        # A basic variable at a bound blocks the linearized path. Pivot it out.
        preferred = (lower < upper) & ~blocked
    return None


def generalized_reduced_gradient(
    problem: OptimizationProblem,
    *,
    options: GeneralizedReducedGradientOptions | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
) -> ConstrainedOptimizationResult:
    """Minimize a smooth objective with the generalized reduced gradient method.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous design with finite, fixed or infinite bounds.
        The method attempts to restore an infeasible start.
    options : GeneralizedReducedGradientOptions | None
        None uses the defaults.
    gradient_function : GradientFunction | None
        Analytic callback (scalar, point) returning one finite gradient component
        per variable. None uses bound-aware finite differences.
    jacobian_function : JacobianFunction | None
        Analytic callback (problem, point) returning inequality and equality
        matrices. Each has one finite row per residual, linear rows first,
        and one column per variable. None uses linear coefficients and finite differences.

    Returns
    -------
    ConstrainedOptimizationResult
        Last design with its constraint values and retained
        :class:`GeneralizedReducedGradientIteration` records.
        CONVERGED requires a small projected reduced gradient and verified stationarity.
        A failed restoration or search gives NO_FEASIBLE_STEP.

    Raises
    ------
    TypeError, ValueError
        Invalid controls, derivative callbacks, multiple starting designs or integer variables.
    """
    options = GeneralizedReducedGradientOptions() if options is None else options
    if not isinstance(options, GeneralizedReducedGradientOptions):
        raise TypeError("options must be GeneralizedReducedGradientOptions.")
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
    result = _generalized_reduced_gradient(
        capped,
        options=options,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
    )
    return replace(result, problem=problem) if capped is not problem else result


@account_evaluations
def _generalized_reduced_gradient(
    problem: OptimizationProblem,
    *,
    options: GeneralizedReducedGradientOptions,
    gradient_function: GradientFunction | None,
    jacobian_function: JacobianFunction | None,
) -> ConstrainedOptimizationResult:
    """Run GRG under the combined callback budget."""
    point = _single_initial_point(problem)
    n = point.size
    evaluator = ObjectiveEvaluator(
        replace(problem, constraints=None, linear_constraints=None), options.evaluation
    )
    policy = options.derivative_policy
    initial_gradient: FloatArray | None = None
    known_derivatives = None
    history: list[ConstrainedIteration] = []
    completed = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    previous: _ReducedStep | None = None

    try:
        values = problem.evaluate_constraints(point)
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
    m = values.inequality.shape[1]
    lower = np.concatenate((problem.bounds.lower, np.zeros(m)))
    upper = np.concatenate((problem.bounds.upper, np.full(m, np.inf)))
    state = np.concatenate((point, np.maximum(-values.inequality[0], 0.0)))
    if not np.isfinite(value):
        status = OptimizationStatus.NO_FINITE_CANDIDATE
        message = "The initial objective is not finite."

    try:
        for iteration in range(1, options.max_iterations + 1):
            if status is OptimizationStatus.NO_FINITE_CANDIDATE:
                break
            work = _Work()
            length = 0.0
            norm: float | None = None
            basic = superbasic = np.empty(0, dtype=np.int64)
            model = None

            # 1. Recover feasibility before any descent step. The initial objective
            # need not decrease because the starting design can violate constraints.
            if not (values.feasible()[0] and values.feasible(options.newton_tolerance)[0]):
                restored = _restore(
                    problem, state, values, lower, upper, basic, jacobian_function, options, work
                )
                if restored is None:
                    status = OptimizationStatus.NO_FEASIBLE_STEP
                    message = "Newton restoration failed at the initial design."
                    break
                trial, residuals = restored
                objective, observation = _objective_observation(
                    evaluator, trial[:n], options.retain_evaluations
                )
                if not np.isfinite(objective):
                    status = OptimizationStatus.NO_FINITE_CANDIDATE
                    message = "The restored design has no finite objective."
                    break
                state, values, value, evaluation = trial, residuals, objective, observation
            elif not np.any(lower[:n] < upper[:n]):
                norm = 0.0
                status = OptimizationStatus.CONVERGED
                message = "All design variables are fixed and the constraints hold."
            else:
                # 2. Linearize at the accepted design, then choose the basic variables.
                point = state[:n]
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
                if iteration == 1:
                    initial_gradient = gradient.copy()
                inequality, equality = _constraint_derivatives(
                    problem, point, values, jacobian_function, policy
                )
                # At the start and after restoration, a tiny positive slack can
                # limit a step below design resolution. Convert that resolution
                # to residual units using the largest movable coefficient per row.
                # Zero must still satisfy each affected Newton equation.
                movable = lower[:n] < upper[:n]
                resolution = 8 * np.finfo(float).eps * np.max(np.abs(point[movable]), initial=1.0)
                with np.errstate(over="ignore"):
                    roundoff = resolution * np.max(np.abs(inequality[:, movable]), axis=1)
                slacks = state[n:]
                near = np.isfinite(roundoff) & (slacks <= roundoff)
                slacks[near & (np.abs(values.inequality[0]) <= options.newton_tolerance)] = 0.0
                known_derivatives = point, gradient, inequality, equality
                if options.retain_derivatives:
                    model = ConstraintLinearization(
                        point=point,
                        objective_gradient=gradient,
                        inequality_jacobian=inequality,
                        equality_jacobian=equality,
                    )

                # 3. Project the reduced gradient and update the superbasic inverse Hessian.
                try:
                    with np.errstate(over="raise", invalid="raise", divide="raise"):
                        step = _reduced_step(
                            _augmented(inequality, equality),
                            gradient,
                            state,
                            lower,
                            upper,
                            previous,
                            work,
                        )
                except (FloatingPointError, np.linalg.LinAlgError):
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "No stable basis or finite reduced direction was available."
                    break
                if step is None:
                    status = OptimizationStatus.NO_FEASIBLE_STEP
                    message = "Bound contacts blocked the available basic directions."
                    break
                basic, superbasic, norm = step.basic, step.superbasic, step.norm
                if norm <= options.tolerance:
                    status = OptimizationStatus.CONVERGED
                    message = "The projected reduced gradient is small enough."
                else:
                    # 4. Stop at the first linearized bound. Restore the equations
                    # at each trial before checking sufficient objective decrease.
                    direction = step.direction
                    with np.errstate(over="ignore", invalid="ignore"):
                        slope = float(step.gradient @ direction[superbasic])
                        limits = np.full(state.size, np.inf)
                        for bound, moving in ((lower, direction < 0), (upper, direction > 0)):
                            limits[moving] = (bound[moving] - state[moving]) / direction[moving]
                    if not np.isfinite(slope) or slope >= 0:
                        status = OptimizationStatus.NUMERICAL_ERROR
                        message = "The reduced direction has no finite descent slope."
                        break
                    alpha = float(np.min(limits, initial=options.initial_step))
                    for _ in range(options.max_backtracks + 1):
                        with np.errstate(over="ignore"):
                            trial = np.clip(state + alpha * direction, lower, upper)
                        # Set exact contacts even when the ratio rounded down.
                        hit = limits == alpha
                        trial[hit] = np.where(direction[hit] > 0, upper[hit], lower[hit])
                        if np.array_equal(trial, state):
                            break
                        if np.all(np.isfinite(trial)):
                            residuals = problem.evaluate_constraints(trial[:n])
                            restored = _restore(
                                problem,
                                trial,
                                residuals,
                                lower,
                                upper,
                                basic,
                                jacobian_function,
                                options,
                                work,
                            )
                            if restored is not None:
                                trial, residuals = restored
                                objective, observation = _objective_observation(
                                    evaluator, trial[:n], options.retain_evaluations
                                )
                                if objective < value and objective <= value + 1e-4 * alpha * slope:
                                    state, values = trial, residuals
                                    value, evaluation = objective, observation
                                    length = alpha
                                    previous = step
                                    break
                        alpha *= 0.5
                    if not length:
                        status = OptimizationStatus.NO_FEASIBLE_STEP
                        message = "No restored trial gave sufficient objective decrease."

            record = GeneralizedReducedGradientIteration(
                iteration=iteration,
                point=state[:n],
                objective_value=value,
                evaluation=evaluation,
                constraints=values,
                basic=basic,
                superbasic=superbasic,
                slacks=state[n:],
                reduced_gradient_norm=norm,
                step_length=length,
                newton_iterations=work.corrections,
                basis_changes=work.exchanges,
                linearization=model,
            )
            history.append(record)
            completed = iteration
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(record):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if status is not OptimizationStatus.MAX_ITERATIONS:
                break
    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)

    return _constrained_result(
        problem,
        state[:n],
        value,
        initial_value,
        values,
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
