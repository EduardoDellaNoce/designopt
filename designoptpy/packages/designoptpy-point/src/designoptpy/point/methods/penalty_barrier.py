# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Penalty and barrier continuation for bounded problems with constraints.

The method replaces the constrained problem by a sequence of box-constrained subproblems. Each
subproblem adds constraint terms to the objective with a fixed factor, and an inner optimizer
solves it. For ``c <= 0`` and ``h = 0``, with the factor mu:

- penalty mode minimizes ``f + (sum(P(c)) + sum(P_e(h))) / mu``. The penalty P grows with the
  violation of an inequality.
- barrier mode minimizes ``f + mu * sum(B(c)) + sum(P_e(h)) / mu``. The barrier B is finite
  only for ``c < 0`` and grows without bound at the boundary, so the designs stay strictly
  inside the inequalities. A design at or outside the boundary gives positive infinity.

P_e is the equality penalty of both modes. The factor update lowers mu, so the penalties grow
stronger and the barrier grows weaker. :class:`ObjectiveEvaluator` builds each subproblem
objective with ``EvaluationOptions(penalty_constant=mu, ...)``. The subproblems add no
multiplier terms; :func:`augmented_lagrangian` is the method that updates multipliers. The
transformed objective guides the inner search only: the records, the stop rule, and the final
checks use the original objective and the original residuals.

Stopping rule
-------------
The run converges when the original objective changes little between two subproblem results
and the result is feasible. The first comparison is against positive infinity, so one
subproblem cannot converge.

Barrier mode also requires a small duality gap. The subproblem minimizes
``f + mu * sum(B(c_i))`` over the box. At its minimizer, stationarity gives the multiplier
estimates ``lambda_i = mu * B'(c_i) >= 0``. For convex f and c_i, the design then minimizes the
Lagrangian ``f + sum(lambda_i * c_i)`` over the box, whose minimum is a lower bound of the
constrained minimum. The objective therefore exceeds the constrained minimum by at most the
duality gap ``sum(lambda_i * (-c_i)) = mu * sum(B'(c_i) * (-c_i))`` (Boyd and Vandenberghe,
Convex Optimization, section 11.3). The natural-log barrier gives ``gap = m * mu`` for m
inequality residuals, and the inverse barrier ``gap = mu * sum(1 / (-c_i))``. For a nonconvex
problem the gap is a local estimate, not a bound. The method estimates each term
``B'(c) * (-c) = -dB / dlog(-c)`` with a central difference in ``log(-c)``, so the gap also
serves a custom barrier.

Without the gap test, a box bound can hold successive results at one design while the barrier
still keeps the design away from an active constraint. For example, minimize ``0.1 * (x - 2)**2``
subject to ``x <= 1`` on ``[0, 3]``. For ``mu >= 0.4`` every subproblem minimizer is ``x = 0``, so
the objective does not change. Penalty mode needs no gap test: a squared penalty vanishes at
feasible designs, and its minimizers approach the active constraints from outside, so the
feasibility requirement stops it only within the constraint tolerance.

The factor is updated only before a next subproblem, so the last factor is the factor of the
returned design.

Stationarity check
------------------
When the stopping rule passes, the final first-order check of
:mod:`designoptpy.point.methods.constrained` tests the original problem at the returned design.
A barrier design lies a distance ``mu / lambda`` inside an active inequality, which can exceed
the activity tolerance of that check. Barrier mode therefore passes the multiplier estimates
``lambda_i = mu * B'(c_i)``, so an inequality with a large multiplier term counts as active. In
the example above, ``lambda = 0.2`` keeps ``x <= 1`` active at ``x = 0.999995``.

Examples
--------
The example uses steepest descent as the inner method, so it is fast and repeatable.

>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem, NonlinearConstraints
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
...     constraints=NonlinearConstraints(inequality=lambda points: points[:, :1]-0.5),
... )
>>> from designoptpy.point import penalty_barrier, PenaltyOptions, steepest_descent
>>> result = penalty_barrier(problem, base_optimizer=steepest_descent,
...                          options=PenaltyOptions(max_iterations=5))
>>> bool(result.objective_value < 1.0)
True
>>> first_outer_residuals = result.history[0].constraints
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.differentiation import DerivativePolicy
from designoptpy.point.evaluation import (
    EvaluationOptions,
    ObjectiveEvaluator,
    PenaltyFunction,
    logarithmic_barrier,
    squared_equality_penalty,
    squared_inequality_penalty,
)
from designoptpy.point.methods._gradient import (
    GradientFunction,
    _budget_message,
    _single_initial_point,
    objective_change_within_tolerance,
)
from designoptpy.point.methods.constrained import (
    JacobianFunction,
    StationarityOptions,
    _BudgetDenialRecorder,
    _constrained_result,
    _objective_evaluator,
    _required_constraints,
)
from designoptpy.point.methods.differential_evolution import (
    DifferentialEvolutionOptions,
    differential_evolution,
)
from designoptpy.point.options import _validate_rng
from designoptpy.point.problem import (
    OptimizationProblem,
    PenalizedObjectiveValues,
    _as_real_scalar,
    _normalize_real_fields,
)
from designoptpy.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    EvaluationBudgetExceededError,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class PenaltyOptions(ImmutableArrayRecord):
    """Options of :func:`penalty_barrier`.

    The penalty or barrier function changes the geometry and the conditioning of the subproblems. A
    squared penalty is smooth but approaches the active constraints from outside. The natural-log
    barrier keeps the designs strictly feasible, and the inverse barrier grows faster near the
    boundary.

    Attributes
    ----------
    derivative_policy : DerivativePolicy, default=DerivativePolicy()
        Steps, step mode, ``typical_x``, and row cap of the finite differences of the final
        stationarity check, which always uses the nominal three-point stencil.
    stationarity : StationarityOptions | None, default=StationarityOptions()
        Options of the final stationarity check; None skips the check.
    initial_penalty_factor : float, default=1.0
        Starting factor mu, finite and positive: the divisor of the penalties and the multiplier of
        the barrier.
    history_stride : int, default=1
        Keep the first, the latest, and every ``history_stride``-th outer record, at least 1.
    history_limit : int | None, default=None
        Keep only this many of the most recent records, at least 0; 0 keeps none. None keeps all.
        ``n_iterations`` and the counts include every iteration, and ``stop_callback`` receives
        every record.
    retain_inner_results : bool, default=True
        True keeps the inner result of each outer iteration in ``PenaltyIteration.inner_result``.
        False stores None; the decisions do not change. One inner result can hold a full inner
        history, so False saves memory in long runs.
    max_iterations : int, default=100
        Largest number of outer iterations (subproblems), at least 0.
    tolerance : float, default=1e-6
        Absolute tolerance of the objective change between successive subproblem results, finite
        and at least 0.
    objective_relative_tolerance : float, default=0.0
        Relative partner of ``tolerance``, finite and at least 0; see
        :func:`~designoptpy.point.objective_change_within_tolerance`.
    duality_gap_tolerance : float, default=1e-6
        Largest accepted barrier duality gap, finite and at least 0, in objective units. Penalty
        mode ignores it. Tradeoff: with the natural-log barrier the run needs
        ``mu <= duality_gap_tolerance / m`` for m inequality residuals; for the default 1e-6 and
        one inequality, this is about 20 halvings from mu = 1. Barrier runs can therefore cost up
        to about 20 times more inner solves than a stop on the objective change alone, in
        exchange for a truthful convergence signal.
    penalty_function : PenaltyFunction, default=squared_inequality_penalty
        Inequality penalty P of penalty mode. It maps residuals of shape (n_samples,
        n_constraints) to values of the same shape, at least 0 or positive infinity.
    barrier_function : PenaltyFunction, default=logarithmic_barrier
        Inequality barrier B of barrier mode, with the same shapes: finite for strictly negative
        residuals and positive infinity elsewhere. :func:`inverse_barrier` is the other provided
        barrier.
    equality_penalty_function : PenaltyFunction, default=squared_equality_penalty
        Equality penalty P_e of both modes, with the same shapes, at least 0 or positive infinity.
        A function that returns zeros removes the equality term. Pass extra settings with a
        closure or ``functools.partial``.
    rng : Generator | int | None, default=0
        Random generator of the default inner :func:`differential_evolution`: a NumPy Generator, a
        seed at least 0, or None for fresh operating-system entropy. One call of
        :func:`penalty_barrier` makes one generator and passes it to every inner solve. A rerun
        therefore repeats its results, and the subproblems still draw different populations,
        because the generator advances across them. The result records its start state in
        ``initial_rng_state``. Another ``base_optimizer`` does not read this option.
    update : Callable[[float, float, int], float] | None, default=None
        Factor update ``(initial_factor, current_factor, iteration) -> next_factor``; None uses
        :func:`penalty_factor_update`. The next factor must be finite and positive.
    stop_callback : StopCallback | None, default=None
        Called after each outer iteration. A True return stops the run with STOPPED.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain.
    """

    initial_penalty_factor: float = 1.0
    history_stride: int = 1
    history_limit: int | None = None
    retain_inner_results: bool = True
    max_iterations: int = 100
    tolerance: float = 1e-6
    objective_relative_tolerance: float = 0.0
    duality_gap_tolerance: float = 1e-6
    penalty_function: PenaltyFunction = squared_inequality_penalty
    barrier_function: PenaltyFunction = logarithmic_barrier
    equality_penalty_function: PenaltyFunction = squared_equality_penalty
    update: Callable[[float, float, int], float] | None = None
    stop_callback: StopCallback | None = None
    rng: Generator | int | None = 0
    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)
    stationarity: StationarityOptions | None = field(default_factory=StationarityOptions)

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy")
        if self.stationarity is not None and not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions or None")
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        if not isinstance(self.retain_inner_results, bool):
            raise TypeError("retain_inner_results must be a boolean.")
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.initial_penalty_factor <= 0.0 or not np.isfinite(self.initial_penalty_factor):
            raise ValueError("initial_penalty_factor must be finite and positive.")
        if self.tolerance < 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and nonnegative.")
        if self.objective_relative_tolerance < 0.0 or not np.isfinite(
            self.objective_relative_tolerance
        ):
            raise ValueError("objective_relative_tolerance must be finite and nonnegative.")
        if self.duality_gap_tolerance < 0.0 or not np.isfinite(self.duality_gap_tolerance):
            raise ValueError("duality_gap_tolerance must be finite and nonnegative.")
        if not (
            callable(self.penalty_function)
            and callable(self.barrier_function)
            and callable(self.equality_penalty_function)
        ):
            raise TypeError(
                "penalty_function, barrier_function, and equality_penalty_function must be "
                "callable."
            )
        if self.update is not None and not callable(self.update):
            raise TypeError("update must be callable when supplied.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        _validate_rng(self.rng)
        ImmutableArrayRecord.__post_init__(self)


BaseOptimizer = Callable[[OptimizationProblem], OptimizationResult]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PenaltyIteration(ConstrainedIteration):
    """One outer iteration: the subproblem result and its endpoint in original terms.

    ``objective_value`` and ``constraints`` hold the original objective and residuals at ``point``.
    The transformed objective of the subproblem is in ``inner_result``.

    Attributes
    ----------
    inner_result : OptimizationResult | None
        Result of the inner solve; None when ``PenaltyOptions.retain_inner_results`` is False.
    penalty_factor : float
        Factor mu of this subproblem.
    duality_gap : float | None
        Barrier duality gap at ``point``; positive infinity when an inequality residual is not
        negative. None in penalty mode.
    """

    inner_result: OptimizationResult | None
    penalty_factor: float
    duality_gap: float | None = None


def penalty_factor_update(initial_penalty: float, current_penalty: float, iteration: int) -> float:
    """Return half the current factor, the default factor update of :func:`penalty_barrier`.

    The function has the signature of ``PenaltyOptions.update`` and ignores ``initial_penalty``
    and ``iteration``.

    Parameters
    ----------
    initial_penalty : float
        Starting factor; not used.
    current_penalty : float
        Current factor, finite and positive.
    iteration : int
        Completed outer iteration, from 1; not used.

    Returns
    -------
    float
        ``current_penalty / 2``. A subnormal input can round it to zero, which
        :func:`penalty_barrier` then rejects.

    Raises
    ------
    ValueError
        ``current_penalty`` is not a finite positive real number.
    """

    del initial_penalty, iteration
    value = _as_real_scalar(current_penalty, name="current_penalty")
    if value <= 0.0 or not np.isfinite(value):
        raise ValueError("current_penalty must be finite and positive.")
    return value / 2.0


def _penalized_values(
    points: FloatArray, *, evaluator: ObjectiveEvaluator
) -> FloatArray | PenalizedObjectiveValues:
    """Return the transformed objective of each design row for one fixed factor.

    A batch that holds positive infinity, from the barrier or from overflow of a large penalty, is
    wrapped in :class:`PenalizedObjectiveValues`. That marker lets the inner solver accept positive
    infinity as a rejection, while a nonfinite raw model output still raises.

    Parameters
    ----------
    points : FloatArray
        Design rows, shape (n_samples, n_variables).
    evaluator : ObjectiveEvaluator
        Evaluator of the problem with its constraint sources and the penalty policy of the current
        outer iteration.

    Returns
    -------
    FloatArray | PenalizedObjectiveValues
        Transformed objective of each row, shape (n_samples,).

    Raises
    ------
    ValueError
        The evaluator rejects a callback output, or the merit holds NaN or negative infinity.
    """

    values = evaluator.values(as_float_array(points, name="points"))
    if np.any(np.isposinf(values)):
        return PenalizedObjectiveValues(values)
    return values


def _barrier_multiplier_estimates(
    inequality: FloatArray, factor: float, barrier_function: PenaltyFunction
) -> FloatArray:
    """Estimate the inequality multipliers ``lambda = factor * B'(c)`` of a barrier design.

    A central difference in ``log(-c)`` with offset 1e-3 estimates ``B'(c) * (-c) = -dB / dlog(-c)``
    inside the barrier domain; dividing by ``-c`` gives ``B'(c)``. The difference is exact for the
    natural-log barrier and has a relative error of about 2e-7 for the inverse barrier.

    Parameters
    ----------
    inequality : FloatArray
        Strictly negative inequality residuals of one design, shape (1, n_inequalities).
    factor : float
        Barrier factor of the subproblem, positive.
    barrier_function : PenaltyFunction
        Barrier of the subproblem.

    Returns
    -------
    FloatArray
        Multiplier estimates, shape (n_inequalities,).
    """

    log_offset = 1e-3
    nearer_boundary = as_float_array(
        barrier_function(inequality * np.exp(-log_offset)), name="barrier_function"
    )
    farther_from_boundary = as_float_array(
        barrier_function(inequality * np.exp(log_offset)), name="barrier_function"
    )
    return (
        factor * (nearer_boundary - farther_from_boundary) / (2.0 * log_offset) / (-inequality)
    ).reshape(-1)


def _barrier_duality_gap(
    inequality: FloatArray, factor: float, barrier_function: PenaltyFunction
) -> float:
    """Return the barrier duality gap ``factor * sum(B'(c) * (-c))`` of one design.

    The gap is positive infinity when an inequality residual is not negative, and 0 without
    inequality residuals.

    Parameters
    ----------
    inequality : FloatArray
        Inequality residuals of one design, shape (1, n_inequalities).
    factor : float
        Barrier factor of the subproblem, positive.
    barrier_function : PenaltyFunction
        Barrier of the subproblem.
    """

    if np.any(inequality >= 0.0):
        return float("inf")
    multipliers = _barrier_multiplier_estimates(inequality, factor, barrier_function)
    return float(np.sum(multipliers * (-inequality.reshape(-1))))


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
    """Minimize a constrained objective with penalty or barrier continuation.

    The module docstring explains the method. Each outer iteration solves one transformed
    subproblem with ``base_optimizer``, evaluates the original objective and residuals at its
    result, and updates the factor. Inner statuses such as MAX_ITERATIONS, STALLED,
    NO_FEASIBLE_STEP, or a MAX_EVALUATIONS from the own limit of the inner solver do not stop the
    outer loop: an inexact inner solve is acceptable for continuation, and the outer tests judge
    its design. A denial by the problem evaluation budget does stop it (see Returns).

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous initial design, the bounds, and at least one constraint source.
    base_optimizer : BaseOptimizer
        Scalar optimizer of each subproblem. It decides which bounds it accepts:
        :func:`differential_evolution` needs finite bounds, and :func:`quasi_newton` accepts
        outward infinite bounds.
    options : PenaltyOptions | None
        None uses ``PenaltyOptions()``.
    barrier : bool
        True uses ``options.barrier_function`` for the inequalities; False uses
        ``options.penalty_function``. Barrier mode requires ``base_optimizer`` to have the
        attribute ``supports_infinite_objective=True``. :func:`differential_evolution` and
        :func:`genetic_algorithm` have it. A wrapper, such as a ``functools.partial`` object, does
        not inherit it; set it on the wrapper.
    gradient_function : GradientFunction | None
        Analytic ``(scalar, point) -> gradient`` callback of the final stationarity check. It
        differentiates the original objective, not the subproblem objective. None uses finite
        differences.
    jacobian_function : JacobianFunction | None
        Analytic ``(problem, point) -> (inequality, equality)`` callback of the final stationarity
        check, one residual per row; an absent family has shape (0, n_variables). None uses finite
        differences.

    Returns
    -------
    ConstrainedOptimizationResult
        Final design with its original objective and residuals, the :class:`PenaltyIteration`
        records, and the counts. The status is CONVERGED when the stopping rule and the
        stationarity check pass, and STALLED when only the check fails. An inner STOPPED or a
        True ``stop_callback`` gives STOPPED, and an inner NUMERICAL_ERROR gives NUMERICAL_ERROR.
        The other statuses are MAX_ITERATIONS and MAX_EVALUATIONS. Budget stops follow
        :mod:`designoptpy.point.methods.constrained`, also for a denial inside an inner solve that
        the inner optimizer caught; the interrupted subproblem has no record.

    Raises
    ------
    ValueError
        The problem has no constraint source, barrier mode has a base optimizer without
        ``supports_infinite_objective=True`` (checked before any evaluation), an inner result is
        not one finite design inside the bounds, or a factor update is not finite and positive.
    TypeError
        ``base_optimizer`` does not return an OptimizationResult.

    Notes
    -----
    The default :func:`differential_evolution` needs no derivatives and tolerates rugged or
    discontinuous subproblems, but it costs many evaluations and solves each subproblem only
    approximately. On ``min x**2 + y**2`` subject to ``x + y >= 1``, the default run evaluates the
    objective tens of thousands of times and ends near, but not at, the optimum (0.5, 0.5); the
    stationarity check then reports STALLED. With ``base_optimizer=quasi_newton``, the same
    problem converges within 1e-6 with far fewer evaluations. For smooth problems, pass a
    gradient-based base optimizer.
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
    # The original objective has no constraint term, so its evaluator calls no constraint
    # callback. The loop below evaluates the residuals explicitly where it uses them.
    original_evaluator = _objective_evaluator(problem)
    # The base optimizer decides which bounds it accepts; this outer loop needs none.
    initial = _single_initial_point(problem)
    try:
        initial_objective_value = original_evaluator.scalar(initial)
        current_constraints = constraints(initial)
    except EvaluationBudgetExceededError as error:
        # The start has no complete evaluation, so no design is accepted.
        return _constrained_result(
            problem,
            initial,
            float("nan"),
            float("nan"),
            None,
            [],
            OptimizationStatus.MAX_EVALUATIONS,
            _budget_message(error),
            original_evaluator,
            n_iterations=0,
        )
    current, current_objective_value = initial.copy(), initial_objective_value
    # One generator of this invocation advances across the default inner solves. A seed bound to
    # the inner options would repeat one stream in every subproblem.
    inner_optimizer = base_optimizer
    initial_rng_state = None
    if base_optimizer is differential_evolution:
        generator = np.random.default_rng(options.rng)
        initial_rng_state = copy.deepcopy(generator.bit_generator.state)
        inner_optimizer = partial(
            differential_evolution, options=DifferentialEvolutionOptions(rng=generator)
        )
    # No subproblem was solved before the first one, so its objective change is infinite.
    previous_objective_value = np.inf
    factor = options.initial_penalty_factor
    history: list[ConstrainedIteration] = []
    completed_iterations = 0
    gradient_unavailable = hessian_unavailable = False
    hessian_vector_products = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum outer iterations reached."
    try:
        for iteration in range(1, options.max_iterations + 1):
            # The evaluation layer divides penalties by the factor and multiplies the barrier by it.
            # Equalities receive the same equality penalty in both modes.
            policy = (
                EvaluationOptions(
                    penalty_constant=factor,
                    inequality_barrier=options.barrier_function,
                    equality_penalty=options.equality_penalty_function,
                )
                if barrier
                else EvaluationOptions(
                    penalty_constant=factor,
                    inequality_penalty=options.penalty_function,
                    equality_penalty=options.equality_penalty_function,
                )
            )
            # The recorder keeps a budget denial that the inner optimizer catches.
            penalized = _BudgetDenialRecorder(
                partial(_penalized_values, evaluator=ObjectiveEvaluator(problem, policy))
            )

            subproblem = OptimizationProblem(
                objective=penalized,
                initial_design=current,
                bounds=problem.bounds,
                name="penalized_subproblem",
            )
            original_evaluator.subproblem_evaluations += 1
            subresult = inner_optimizer(subproblem)
            if not isinstance(subresult, OptimizationResult):
                raise TypeError("base_optimizer must return OptimizationResult")
            hessian_vector_products += subresult.counts.hessian_vector_products
            if subresult.counts.gradient is None:
                gradient_unavailable = True
            else:
                original_evaluator.gradient_evaluations += subresult.counts.gradient
            if subresult.counts.hessian is None:
                hessian_unavailable = True
            else:
                original_evaluator.hessian_evaluations += subresult.counts.hessian
            if penalized.denial is not None:
                # The inner solve stopped on the outer budget, so its design is not judged.
                raise penalized.denial
            candidate = as_float_array(subresult.point, name="base_optimizer point")
            if (
                candidate.shape != current.shape
                or not np.all(np.isfinite(candidate))
                or not np.all(problem.bounds.contains(candidate))
            ):
                raise ValueError("base_optimizer point must be a finite in-bounds design vector")
            next_objective_value = original_evaluator.scalar(candidate)
            next_constraints = constraints(candidate)
            # The first previous value is +inf, so the first comparison never passes.
            converged = objective_change_within_tolerance(
                previous_objective_value,
                next_objective_value,
                absolute_tolerance=options.tolerance,
                relative_tolerance=options.objective_relative_tolerance,
            ) and bool(next_constraints.feasible()[0])
            # A box bound can hold successive barrier results at one design while the barrier still
            # keeps it away from the constraint. The duality gap bounds the remaining improvement.
            duality_gap = (
                _barrier_duality_gap(next_constraints.inequality, factor, options.barrier_function)
                if barrier
                else None
            )
            if duality_gap is not None and converged:
                converged = duality_gap <= options.duality_gap_tolerance
            record = PenaltyIteration(
                iteration=iteration,
                point=candidate.copy(),
                objective_value=next_objective_value,
                constraints=next_constraints,
                inner_result=subresult if options.retain_inner_results else None,
                penalty_factor=factor,
                duality_gap=duality_gap,
            )
            history.append(record)
            completed_iterations = iteration
            previous_objective_value = next_objective_value
            current, current_objective_value, current_constraints = (
                candidate,
                next_objective_value,
                next_constraints,
            )
            _retain_history(history, options.history_stride, options.history_limit)
            # A stop request of the outer or the inner callback ends the run after this completed
            # outer iteration, before the failure and convergence tests. The callback sees every
            # completed record, also when the history keeps none. The loop reads the inner status
            # from its local result, so dropping the record's inner result changes no decision.
            if (
                options.stop_callback is not None and options.stop_callback(record)
            ) or subresult.status is OptimizationStatus.STOPPED:
                status = OptimizationStatus.STOPPED
                message = "Stopped by outer or inner callback."
                break
            # A failed inner solve gives no evidence for outer convergence.
            if subresult.status is OptimizationStatus.NUMERICAL_ERROR:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "Inner optimizer reported a numerical failure."
                break
            if converged:
                status = OptimizationStatus.CONVERGED
                message = "Outer objective and feasibility tolerances are satisfied."
                break
            # Update the factor only for a next subproblem: an unused factor is never
            # requested, so the last factor stays the factor of the returned design.
            if iteration < options.max_iterations:
                update = options.update or penalty_factor_update
                factor = _as_real_scalar(
                    update(options.initial_penalty_factor, factor, iteration), name="update"
                )
                if factor <= 0.0 or not np.isfinite(factor):
                    raise ValueError("penalty update must return a finite positive value.")
    except EvaluationBudgetExceededError as error:
        # A budget stop keeps the last accepted design, its residuals, and its history.
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)
    # A barrier design lies a distance mu / lambda inside an active inequality. The multiplier
    # estimates mu * B'(c) keep such an inequality active in the final stationarity check.
    inequality_multipliers = (
        _barrier_multiplier_estimates(
            current_constraints.inequality, factor, options.barrier_function
        )
        if barrier
        and status is OptimizationStatus.CONVERGED
        and current_constraints.inequality.size > 0
        else None
    )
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
        n_iterations=completed_iterations,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
        derivative_policy=options.derivative_policy,
        stationarity=options.stationarity,
        inequality_multipliers=inequality_multipliers,
    )
    return replace(
        result,
        counts=replace(
            result.counts,
            gradient=None if gradient_unavailable else result.counts.gradient,
            hessian=None if hessian_unavailable else result.counts.hessian,
            hessian_vector_products=hessian_vector_products,
        ),
        initial_rng_state=initial_rng_state,
    )
