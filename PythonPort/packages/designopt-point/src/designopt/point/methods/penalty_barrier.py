"""Outer penalty/barrier iterations around an injected scalar optimizer.

In penalty mode, add (sum(max(c, 0)**2) + sum(h**2))/factor to the base
objective, where c <= 0 and h = 0 are the constraint conventions. Halving
factor therefore strengthens the penalty. Solve this transformed subproblem,
check the candidate against the original constraints, update factor, and repeat.
The default inner method is differential evolution; the example uses steepest
descent to make the scalar subproblem deterministic.

Barrier mode requires an inner solver explicitly supporting infinite objective
values. The implementation rejects incompatible backends before evaluation.
History records original-problem evaluator values and residuals at outer
endpoints, rather than the transformed objective minimized by the inner solve.
Termination requires small objective change and feasibility, followed by the
shared first-order stationarity check.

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

from designopt.core.arrays import ImmutableArrayRecord
from designopt.core.numdiff import DerivativePolicy
from designopt.point._accounting import account_evaluations
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.methods._constrained import (
    GradientFunction,
    JacobianFunction,
    StationarityOptions,
    _constrained_result,
    _required_constraints,
    _single_initial,
)
from designopt.point.methods.differential_evolution import differential_evolution
from designopt.point.options import _validate_integer
from designopt.point.problem import (
    FloatArray,
    NonlinearConstraints,
    OptimizationProblem,
    _as_real_array,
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
    """Outer penalty/barrier method controls.

    Attributes
    ----------
    derivative_policy : DerivativePolicy
        Bound-aware numerical gradient, Jacobian and Hessian relative steps.
        Supplied analytic providers remain in use during final verification.
    stationarity : StationarityOptions
        Final verification, active-set and descent-LP settings; verification
        remains enabled by default.
    initial_penalty_factor : float
        Starting weight applied to the constraint-violation penalty term.
    history_stride : int
        Retain first, latest, and each stride-th completed iteration.
    history_limit : int | None
        Optional positive cap retaining the latest selected records; counts
        and completed iterations remain independent of trace retention.
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Absolute objective-change convergence tolerance.
    update : Callable[[float, float, int], float] | None
        Custom function computing the next penalty factor from
        ``(initial_factor, current_factor, iteration)``, used in place
        of the default update rule when supplied.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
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
        _normalize_real_fields(self)
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy")
        if not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions")
        _validate_integer(self.history_stride, "history_stride", 1)
        if self.history_limit is not None:
            _validate_integer(self.history_limit, "history_limit", 1)
        _validate_integer(self.max_iterations, "max_iterations", 0)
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
    """Outer penalty step retaining the inner optimizer's termination evidence.

    Attributes
    ----------
    inner_result : OptimizationResult
        Validated inner result used to select the accepted outer candidate.
    """

    inner_result: OptimizationResult


def penalty_factor_update(initial_penalty: float, current_penalty: float, iteration: int) -> float:
    """Return the toolbox's default geometric penalty-factor update.

    ``initial_penalty`` and ``iteration`` remain explicit so the function can
    be replaced by state-aware policies with the same callback contract.

    Parameters
    ----------
    initial_penalty : float
        Original positive factor retained for compatible state-aware update callbacks.
    current_penalty : float
        Current positive factor; the default policy returns half this value.
    iteration : int
        Zero-based algorithm iteration index.

    Returns
    -------
    float
        Next positive penalty factor, equal to half ``current_penalty``.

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
    constraints: NonlinearConstraints,
    factor: float,
    barrier: bool,
) -> FloatArray:
    """Evaluate one fixed-factor penalty or barrier subproblem."""

    samples = _as_real_array(points, name="points")
    base = objective_evaluator.evaluate(samples)[0]
    residuals = constraints.evaluate(samples)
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
    return base + penalty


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
    """Repeatedly solve penalized subproblems while updating the penalty factor.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    base_optimizer : BaseOptimizer, default=differential_evolution
        Scalar optimizer applied to each penalized or barrier subproblem.
    options : PenaltyOptions | None
        Initial penalty factor, outer iteration budget, convergence tolerance,
        update callback, and stop callback; :class:`PenaltyOptions` defaults are
        used when omitted.
    barrier : bool
        Use a logarithmic inequality barrier with squared equality penalties
        when true; otherwise use squared inequality and equality penalties.
        Barrier mode requires an
        injected backend declaring ``supports_infinite_objective=True``; native
        finite-objective backends are rejected before evaluating the model.

    gradient_function : GradientFunction | None
        Optional scalar objective-gradient provider for final stationarity.
    jacobian_function : JacobianFunction | None
        Optional constraint-Jacobian provider for final stationarity.

    Returns
    -------
    ConstrainedOptimizationResult
        Best constrained design/objective/residuals, outer-loop termination
        data, evaluation counts, and per-iteration point, objective, and constraint records.

    """

    options = PenaltyOptions() if options is None else options
    if barrier and not getattr(base_optimizer, "supports_infinite_objective", False):
        raise ValueError(
            "barrier requires a base_optimizer declaring supports_infinite_objective=True; "
            "native finite-objective solvers are incompatible"
        )
    constraints = _required_constraints(problem)
    original_evaluator = ObjectiveEvaluator(problem)
    objective_evaluator = ObjectiveEvaluator(replace(problem, constraints=None))
    initial = _single_initial(problem)
    initial_objective_value = original_evaluator.scalar(initial)
    current, current_objective_value = initial.copy(), initial_objective_value
    current_constraints = constraints.evaluate(current)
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
        candidate = _as_real_array(subresult.point, name="base_optimizer point")
        if (
            candidate.shape != current.shape
            or not np.all(np.isfinite(candidate))
            or not np.all(problem.bounds.contains(candidate))
        ):
            raise ValueError("base_optimizer point must be a finite in-bounds design vector")
        next_objective_value = original_evaluator.scalar(candidate)
        next_constraints = constraints.evaluate(candidate)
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
