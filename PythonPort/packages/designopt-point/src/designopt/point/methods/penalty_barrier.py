"""Solve bounded constraint-penalty subproblems with a configurable inner optimizer.

Accept one continuous initial point, finite bounds, and configured constraints. Use differential
evolution for inner solves by default. Return original evaluator objectives, actual residuals,
counts, and outer records containing the inner result. Require small objective change and
feasibility, then apply the optional final first-order stationarity check. This check searches
linearized feasible directions for significant first-order objective decrease. Inner STOPPED and
NUMERICAL_ERROR statuses propagate to the outer result. Barrier mode requires a base optimizer that
declares supports_infinite_objective=True. differential_evolution declares it. A wrapper, such as
functools.partial, must declare it itself. The check occurs before any model evaluation.

For c <= 0 and h = 0, penalty mode adds (sum(max(c, 0)**2) + sum(h**2))/factor. The default update
halves factor, so squared violation penalties become stronger. Barrier mode adds
factor*sum(-log(-c)) for strictly negative inequalities and sum(h**2)/factor for equalities. An
inequality at or outside its barrier boundary gives positive infinity. Smaller factor weakens the
inequality barrier and strengthens equality penalties. These transformed objectives guide each inner
search; final checks use the original constraint residuals. The repeatable example uses steepest
descent in place of the default inner method.

Examples
--------
>>> import numpy as np
>>> from designopt.point import OptimizationProblem, NonlinearConstraints
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
...     constraints=NonlinearConstraints(inequality=lambda points: points[:, :1]-0.5),
... )
>>> from designopt.point import penalty_barrier, PenaltyOptions, steepest_descent
>>> result = penalty_barrier(problem, base_optimizer=steepest_descent,
...                          options=PenaltyOptions(max_iterations=5))
>>> bool(result.objective_value < 1.0)
True
>>> first_outer_residuals = result.history[0].constraints

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial

import numpy as np

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designopt.core.validation import validate_integer
from designopt.point._accounting import account_evaluations
from designopt.point.differentiation import DerivativePolicy
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.methods._gradient import (
    GradientFunction,
    _single_initial_point,
)
from designopt.point.methods.constrained import (
    ConstraintEvaluator,
    JacobianFunction,
    StationarityOptions,
    _constrained_result,
    _required_constraints,
)
from designopt.point.methods.differential_evolution import differential_evolution
from designopt.point.problem import (
    OptimizationProblem,
    PenalizedObjectiveValues,
    _as_real_scalar,
    _normalize_real_fields,
)
from designopt.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class PenaltyOptions(ImmutableArrayRecord):
    """Configure outer constraint-penalty solves and final first-order verification.

    Default to initial_penalty_factor=1, max_iterations=100, and tolerance=1e-6. The factor divides
    squared penalties; smaller values strengthen them. Use the default factor-halving update unless
    update supplies a replacement callback. StationarityOptions enables final feasible-descent
    verification by default. History stride and limits control retained outer records rather than
    actual inner work.

    Attributes
    ----------
    derivative_policy : DerivativePolicy
        Relative steps for numerical gradients, Jacobians, and Hessians inside bounds.
        Use supplied analytic providers during final verification too.
    stationarity : StationarityOptions
        Controls for final verification, active inequalities, and feasible-descent
        linear programs. Enable verification by default.
    initial_penalty_factor : float
        Positive divisor for squared constraint penalties and multiplier for the inequality barrier.
    history_stride : int
        Retain the first and latest completed iterations, and every history_stride iterations.
        A positive integer.
    history_limit : int | None
        Positive optional limit on retained records. Keep the latest selected records.
        Retention does not change counts or completed iterations.
    max_iterations : int
        Maximum number of algorithm iterations. A nonnegative integer.
    tolerance : float
        Absolute objective-change convergence tolerance.
    update : Callable[[float, float, int], float] | None
        Custom function computing the next penalty factor from
        ``(initial_factor, current_factor, iteration)``, used in place
        of the default update rule when supplied.
    stop_callback : StopCallback | None
        Optional callback called after each iteration. Return true to request termination.
    """

    initial_penalty_factor: float = 1.0
    history_stride: int = 1
    history_limit: int | None = None
    max_iterations: int = 100
    tolerance: float = 1e-6
    update: Callable[[float, float, int], float] | None = None
    stop_callback: StopCallback | None = None
    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)
    stationarity: StationarityOptions = field(default_factory=StationarityOptions)

    def __post_init__(self) -> None:
        """Validate the initial penalty divisor, outer limits, and supplied policies.

        Require a positive finite factor and nonnegative objective-change tolerance.
        The divisor controls violation strength.
        Final verification separately checks feasibility and stationarity.

        Raises
        ------
        TypeError
            If integer controls, policy objects, or supplied callbacks have incompatible types.
        ValueError
            If counts, the penalty factor, or tolerance violate their declared limits.
        """
        _normalize_real_fields(self)
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy")
        if not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions")
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.initial_penalty_factor <= 0.0 or not np.isfinite(self.initial_penalty_factor):
            raise ValueError("initial_penalty_factor must be finite and positive.")
        if self.tolerance < 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and nonnegative.")
        if self.update is not None and not callable(self.update):
            raise TypeError("update must be callable when supplied.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


BaseOptimizer = Callable[[OptimizationProblem], OptimizationResult]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PenaltyIteration(ConstrainedIteration):
    """Record one outer endpoint and its inner optimization result.

    Store the original evaluator scalar and actual constraint residuals. inner_result preserves the
    transformed subproblem's objective and termination evidence. These values differ because the
    inner objective contains additional penalty or barrier terms.

    Attributes
    ----------
    inner_result : OptimizationResult
        Validated inner result used to select the accepted outer candidate.
    """

    inner_result: OptimizationResult


def penalty_factor_update(initial_penalty: float, current_penalty: float, iteration: int) -> float:
    """Return half the current positive finite penalty factor.

    Ignore initial_penalty and iteration in this default policy. Keep those arguments for custom
    state-dependent update callbacks with the same interface. Halving the denominator strengthens
    squared penalties and weakens the logarithmic inequality barrier.

    Parameters
    ----------
    initial_penalty : float
        Original positive factor retained for compatible state-aware update callbacks.
    current_penalty : float
        Current positive factor; the default policy returns half this value.
    iteration : int
        One-based (first index is 1) outer iteration index; unused by the default policy.

    Returns
    -------
    float
        Half ``current_penalty``. A subnormal input can round this result to zero.
        The outer solver rejects a nonpositive updated factor before its next inner solve.

    Raises
    ------
    ValueError
        If current_penalty is not a positive finite real scalar.
    """

    del initial_penalty, iteration
    value = _as_real_scalar(current_penalty, name="current_penalty")
    if value <= 0.0 or not np.isfinite(value):
        raise ValueError("current_penalty must be finite and positive.")
    return value / 2.0


def _penalized_values(
    points: FloatArray,
    *,
    objective_evaluator: ObjectiveEvaluator,
    constraints: ConstraintEvaluator,
    factor: float,
    barrier: bool,
) -> FloatArray | PenalizedObjectiveValues:
    """Return scalar objectives for one fixed-factor penalty or barrier batch.

    Evaluate base objective rows and their inequality/equality residuals. Penalty mode divides
    squared positive inequality and equality residuals by factor. Barrier mode uses logarithms for
    strictly negative inequalities and positive infinity at or beyond their boundary. Its equality
    penalties still divide by factor. Fixed factor state gives the inner solver one unchanged
    transformed objective. Mark batches containing positive infinity with PenalizedObjectiveValues.
    This marker preserves barrier rejection without allowing non-finite raw model outputs.
    Floating-point overflow of a large squared residual, or of its quotient by a small factor, also
    gives positive infinity and the same marker, so the marker alone does not prove a barrier.

    For a row with base value f, inequality residuals c, and equality residuals h, penalty mode
    returns ``f + (sum(max(c, 0)**2) + sum(h**2)) / factor``. Barrier mode returns
    ``f + factor * sum(-log(-c)) + sum(h**2) / factor``, with ``-log(-c) = inf`` for
    ``c >= 0``. A barrier term is negative for ``c < -1``.

    Parameters
    ----------
    points : FloatArray
        Design rows, shape (n_samples, n_variables).
    objective_evaluator : ObjectiveEvaluator
        Evaluator of the base scalar objective.
    constraints : ConstraintEvaluator
        Evaluator of all constraint sources.
    factor : float
        Positive finite penalty factor of the current outer iteration.
    barrier : bool
        True selects the logarithmic inequality barrier; False selects squared penalties.

    Returns
    -------
    FloatArray | PenalizedObjectiveValues
        Transformed objective per row, shape (n_samples,). A batch with any positive infinite
        value, from the barrier or from overflow, is wrapped in ``PenalizedObjectiveValues``.
        Other batches are finite when the intermediate arithmetic stays representable. With a
        very large barrier factor, ``factor * sum(-log(-c))`` can overflow to negative infinity,
        and adding an infinite equality penalty then gives NaN. Such a batch is returned
        unwrapped.

    Raises
    ------
    ValueError
        A batch contains positive infinity together with negative infinity or NaN, which
        ``PenalizedObjectiveValues`` rejects, or the objective evaluator rejects its callback
        outputs.
    """

    samples = as_float_array(points, name="points")
    base = objective_evaluator.values(samples)
    residuals = constraints(samples)
    if barrier:
        inequality = np.full(residuals.inequality.shape, np.inf)
        feasible = residuals.inequality < 0.0
        inequality[feasible] = -np.log(-residuals.inequality[feasible])
        penalty = factor * np.sum(inequality, axis=1)
        penalty += np.sum(residuals.equality**2, axis=1) / factor
    else:
        penalty = (
            np.sum(np.maximum(residuals.inequality, 0.0) ** 2, axis=1)
            + np.sum(residuals.equality**2, axis=1)
        ) / factor
    values = base + penalty
    if np.any(np.isposinf(values)):
        return PenalizedObjectiveValues(values)
    return values


@account_evaluations
def penalty_barrier(
    problem: OptimizationProblem,
    *,
    base_optimizer: BaseOptimizer = differential_evolution,
    options: PenaltyOptions | None = None,
    barrier: bool = False,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
) -> ConstrainedOptimizationResult:
    """Solve bounded transformed subproblems and update their penalty factor.

    Use one continuous initial point, configured constraints, and the selected scalar base
    optimizer. Validate returned inner designs against shape, finiteness, and bounds. Retain the
    original evaluator objective and actual residuals at each outer endpoint. Return counts and
    inner termination evidence, propagating inner stops or numerical failures. Default factor
    updates strengthen violations; feasibility and final stationarity separately qualify stagnation
    convergence. The stationarity check searches linearized feasible directions for significant
    first-order objective decrease.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem containing the objective, constraints, bounds, and initial design.
    base_optimizer : BaseOptimizer, default=differential_evolution
        Scalar optimizer applied to each penalized or barrier subproblem.
    options : PenaltyOptions | None
        Initial penalty factor, outer budget, tolerance, factor update, and stop callback.
        If omitted, use :class:`PenaltyOptions` defaults.
    barrier : bool
        Use a logarithmic inequality barrier with squared equality penalties
        when true; otherwise use squared inequality and equality penalties.
        Barrier mode requires ``base_optimizer.supports_infinite_objective`` to be true.
        :func:`differential_evolution` sets this attribute. A wrapper does not inherit it:
        set it on a ``functools.partial`` object or other wrapper that you pass.
        A solver without the attribute is rejected before model evaluation.

    gradient_function : GradientFunction | None
        Optional ``(scalar, copied_point) -> gradient`` callback for final
        stationarity. Differentiate the original evaluator scalar, not the inner
        penalty or barrier objective. Return one finite real component per variable;
        the result is flattened to shape ``(n_variables,)``.
    jacobian_function : JacobianFunction | None
        Optional ``(problem, copied_point) -> (inequality, equality)`` callback
        for final stationarity. Return finite real Jacobians with one actual
        residual per row and one variable per column. An absent family has
        shape ``(0, n_variables)``. If either provider is omitted, final
        verification uses bound-aware finite differences under derivative_policy.

    Returns
    -------
    ConstrainedOptimizationResult
        Returned design, objective, residuals, status, and evaluation counts.
        Include retained design, objective, and constraint records for outer iterations.

    Notes
    -----
    The default base optimizer, differential evolution, needs no derivatives and tolerates
    rugged or discontinuous subproblems. It costs many objective evaluations and solves each
    subproblem only approximately. On the smooth problem ``min x**2 + y**2`` subject to
    ``x + y >= 1``, the default run evaluates the objective about 50,000 times. It ends
    0.002 from the optimum (0.5, 0.5), and the final stationarity check reports
    ``no_feasible_step``. With ``base_optimizer=quasi_newton``, the same problem converges
    to within 1e-6 after about 730 evaluations. For smooth problems, pass a gradient-based
    base optimizer.
    """

    options = PenaltyOptions() if options is None else options
    # A barrier gives positive infinity outside the feasible region. Only a solver that declares
    # that it handles such values can solve the barrier subproblem.
    if barrier and not getattr(base_optimizer, "supports_infinite_objective", False):
        raise ValueError(
            "barrier requires a base_optimizer declaring supports_infinite_objective=True; "
            "finite-objective solvers are incompatible"
        )
    constraints = _required_constraints(problem)
    original_evaluator = ObjectiveEvaluator(problem)
    objective_evaluator = ObjectiveEvaluator(replace(problem, constraints=None))
    initial = _single_initial_point(problem)
    initial_objective_value = original_evaluator.scalar(initial)
    current, current_objective_value = initial.copy(), initial_objective_value
    current_constraints = constraints(current)
    factor = options.initial_penalty_factor
    history: list[ConstrainedIteration] = []
    gradient_unavailable = hessian_unavailable = False
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum outer iterations reached."
    for iteration in range(1, options.max_iterations + 1):
        penalized = partial(
            _penalized_values,
            objective_evaluator=objective_evaluator,
            constraints=constraints,
            factor=factor,
            barrier=barrier,
        )

        subproblem = OptimizationProblem(
            objective=penalized,
            initial_design=current,
            bounds=problem.bounds,
            name="penalized_subproblem",
        )
        original_evaluator.subproblem_evaluations += 1
        subresult = base_optimizer(subproblem)
        if not isinstance(subresult, OptimizationResult):
            raise TypeError("base_optimizer must return OptimizationResult")
        if subresult.counts.gradient is None:
            gradient_unavailable = True
        else:
            original_evaluator.gradient_evaluations += subresult.counts.gradient
        if subresult.counts.hessian is None:
            hessian_unavailable = True
        else:
            original_evaluator.hessian_evaluations += subresult.counts.hessian
        candidate = as_float_array(subresult.point, name="base_optimizer point")
        if (
            candidate.shape != current.shape
            or not np.all(np.isfinite(candidate))
            or not np.all(problem.bounds.contains(candidate))
        ):
            raise ValueError("base_optimizer point must be a finite in-bounds design vector")
        next_objective_value = original_evaluator.scalar(candidate)
        next_constraints = constraints(candidate)
        history.append(
            PenaltyIteration(
                iteration=iteration,
                point=candidate.copy(),
                objective_value=next_objective_value,
                constraints=next_constraints,
                inner_result=subresult,
            )
        )
        converged = abs(
            next_objective_value - current_objective_value
        ) <= options.tolerance and bool(next_constraints.feasible()[0])
        current, current_objective_value, current_constraints = (
            candidate,
            next_objective_value,
            next_constraints,
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if subresult.status in (OptimizationStatus.STOPPED, OptimizationStatus.NUMERICAL_ERROR):
            status = subresult.status
            message = "Inner optimizer requested stop or reported numerical failure."
            break
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break
        update = options.update or penalty_factor_update
        factor = _as_real_scalar(
            update(options.initial_penalty_factor, factor, iteration), name="update"
        )
        if factor <= 0.0 or not np.isfinite(factor):
            raise ValueError("penalty update must return a finite positive value.")
        if converged:
            status = OptimizationStatus.CONVERGED
            message = "Outer objective and feasibility tolerances are satisfied."
            break
    result = _constrained_result(
        problem,
        current,
        current_objective_value,
        initial_objective_value,
        current_constraints,
        history,
        status,
        message,
        original_evaluator,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
        derivative_policy=options.derivative_policy,
        stationarity=options.stationarity,
    )
    return replace(
        result,
        counts=replace(
            result.counts,
            gradient=None if gradient_unavailable else result.counts.gradient,
            hessian=None if hessian_unavailable else result.counts.hessian,
        ),
    )
