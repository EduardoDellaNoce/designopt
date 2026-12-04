# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Solve bounded constraint-penalty subproblems with a configurable inner optimizer.

The method accepts one continuous initial point, finite or outward infinite bounds, and
configured constraints. It uses differential evolution for inner solves by default. The base
optimizer decides which bounds it accepts. The default differential evolution needs finite bounds
and raises ValueError for an infinite bound. ``quasi_newton`` accepts outward infinite bounds. The
method returns original evaluator objectives, actual residuals, counts, and outer records
containing the inner result. Convergence requires a small objective change between successive
subproblem results and feasibility. In barrier mode it also requires a duality gap of at most
``duality_gap_tolerance``. Then the method applies the optional final first-order stationarity
check, which searches linearized feasible directions for significant first-order objective
decrease. Inner STOPPED and NUMERICAL_ERROR statuses stop the outer loop and propagate to the outer
result. Barrier mode requires a base optimizer that declares supports_infinite_objective=True.
differential_evolution and genetic_algorithm declare it. A wrapper, such as functools.partial, must
declare it itself. The check occurs before any model evaluation.

The subproblems call the counted callbacks of the run, so the problem ``evaluation_budget`` also
limits the inner solves. When the budget denies a batch, the run stops with MAX_EVALUATIONS at the
last accepted outer design, also when the inner optimizer caught the denial and returned early.
An interrupted inner solve is not evidence for outer progress. A denied initial evaluation returns
the initial design with a NaN objective and no residuals (the budget-stop contract in
:mod:`designoptpy.point.methods.constrained`).

For c <= 0 and h = 0, the subproblem objective is built by :class:`ObjectiveEvaluator` with
``EvaluationOptions(penalty_constant=factor, ...)``. Penalty mode adds
``(sum(P(c)) + sum(P_e(h))) / factor`` with the penalty function P, by default the squared
positive residual :func:`squared_inequality_penalty`. Barrier mode adds ``factor * sum(B(c))``
with the barrier function B, by default the natural-log barrier :func:`logarithmic_barrier`
(``-log(-c)``), and ``sum(P_e(h)) / factor`` for equalities. The equality penalty P_e is
``PenaltyOptions.equality_penalty_function``, by default :func:`squared_equality_penalty`
(``h**2``), in both modes. :func:`inverse_barrier` is the other provided barrier. An inequality
at or outside its barrier boundary gives positive infinity. The
default update halves factor, so penalties become stronger and the barrier becomes weaker. These
transformed objectives guide each inner search; final checks use the original constraint residuals.
The subproblems add no Lagrange multiplier terms and no merit weights. A penalty continuation with
fixed multipliers would duplicate :func:`augmented_lagrangian`, which updates its multipliers.
The repeatable example uses steepest descent in place of the default inner method.

Random generator of the default inner method. ``PenaltyOptions.rng`` has the default seed 0. The
outer invocation makes one generator from it and gives this generator to every inner
differential-evolution solve. A rerun therefore repeats its results, and successive subproblems
still draw different populations, because the generator advances across them. A seed bound once to
the inner options would repeat one stream in every subproblem. A supplied ``base_optimizer`` other
than :func:`differential_evolution` owns its randomness; this option does not reach it.

Stopping rule
-------------
The first previous objective is positive infinity, so one subproblem cannot establish convergence.

In barrier mode the subproblem minimizes ``f(x) + mu * sum(B(g_i(x)))`` over the box, with
factor mu. At its minimizer, stationarity gives the multiplier estimates
``lambda_i = mu * B'(g_i) >= 0``. For convex f and g_i, the design then minimizes the Lagrangian
``f + sum(lambda_i * g_i)`` over the box. The minimum of this Lagrangian is a lower bound on the
constrained minimum. The objective therefore exceeds the constrained minimum by at most the
duality gap, ``gap = sum(lambda_i * (-g_i)) = mu * sum(B'(g_i) * (-g_i))`` (Boyd and
Vandenberghe, Convex Optimization, section 11.3). The natural-log barrier gives ``gap = m * mu``
for m inequality residuals. The inverse barrier gives ``gap = mu * sum(1 / (-g_i))``. A residual
that is not negative gives an infinite gap. The method estimates each term
``B'(g) * (-g) = -dB / dlog(-g)`` with a central difference in ``log(-g)`` with offset 1e-3. The
estimate is exact for the natural-log barrier, and the gap also serves custom barriers.

Without this check, a box bound can hold successive results at one design while the barrier
still keeps the design away from an active constraint. For example, minimize ``0.1 * (x - 2)**2``
subject to ``x <= 1`` on ``[0, 3]``. For ``mu >= 0.4``, each subproblem minimizer is ``x = 0``,
so the objective does not change. With the default tolerance 1e-6, the natural-log barrier stops
at ``mu <= 1e-6`` for one residual, about 20 halvings from factor 1. For a nonconvex problem the
gap is a local estimate, not a bound.

Penalty mode needs no gap check. A squared penalty vanishes at feasible designs, and its
minimizers approach active constraints from outside. The feasibility requirement stops it only
within the constraint tolerance.

The method updates the factor only before a next subproblem. The last factor is therefore the
factor of the returned design, and an update callback is not called after the last permitted
subproblem.

Stationarity check
------------------
When the stopping rule passes, the final first-order check of :class:`StationarityOptions` tests
the original problem at the returned design. Its scale uses the projected gradient at the initial
design, which costs one more gradient. A barrier design lies a distance ``mu / lambda`` inside an
active inequality, which can exceed the activity tolerance of the residual test. Barrier mode
therefore passes the multiplier estimates ``lambda_i = mu * B'(g_i)``; a nearby inequality with a
large multiplier term then counts as active. In the example above, ``lambda = 0.2`` keeps
``x <= 1`` active at ``x = 0.999995``.

Examples
--------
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

Here, feasible means that the configured optimization constraints are satisfied.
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
    """Configure outer constraint-penalty solves and final first-order verification.

    The defaults are initial_penalty_factor=1, max_iterations=100, tolerance=1e-6, and
    duality_gap_tolerance=1e-6. The factor divides penalties and multiplies the barrier; smaller
    values strengthen penalties and weaken the barrier. The default factor-halving update applies
    unless update supplies a replacement callback. The default penalty is the squared positive
    inequality residual, the default barrier is the natural-log barrier, and the default equality
    penalty of both modes is the squared equality residual. StationarityOptions
    enables final feasible-descent verification by default. History stride and limits control
    retained outer records rather than actual inner work.

    The penalty or barrier family changes the subproblem geometry and conditioning. A squared
    penalty is smooth but approaches active constraints from outside. The natural-log barrier keeps
    designs strictly feasible, and the inverse barrier grows faster near the boundary.

    Attributes
    ----------
    derivative_policy : DerivativePolicy
        Finite-difference steps, step mode, ``typical_x``, and row cap of the final
        verification; see :class:`~designoptpy.point.DerivativePolicy`. The verification keeps
        the nominal three-point stencil. Supplied analytic providers also serve final
        verification.
    stationarity : StationarityOptions
        Controls for final verification, active inequalities, and feasible-descent
        linear programs. Verification is enabled by default.
    initial_penalty_factor : float
        Positive divisor for constraint penalties and multiplier for the inequality barrier.
    history_stride : int
        The history retains the first and latest completed iterations, and every history_stride
        iterations. A positive integer.
    history_limit : int | None
        None or a nonnegative cap on retained records; ``0`` keeps no record. The history keeps
        the latest selected records. Retention does not change counts or completed iterations,
        and ``stop_callback`` still sees every completed record.
    retain_inner_results : bool
        True (default) keeps the inner optimization result of each outer iteration in
        ``PenaltyIteration.inner_result``. False stores None; the outer endpoints, residuals,
        penalty factors, duality gaps, and every decision stay. One inner result can hold a full
        inner history, so False saves memory for long runs.
    max_iterations : int
        Maximum number of algorithm iterations. A nonnegative integer.
    tolerance : float
        Absolute objective-change convergence tolerance between successive subproblem results.
    objective_relative_tolerance : float
        Finite nonnegative relative partner of ``tolerance``, default 0. The outer rule requires
        an objective change of at most
        ``tolerance + objective_relative_tolerance * max(|f_previous|, |f_current|)``
        (:func:`~designoptpy.point.objective_change_within_tolerance`). Zero keeps the
        absolute rule bit for bit.
    duality_gap_tolerance : float
        Finite nonnegative barrier-mode bound on the remaining objective improvement, in
        objective units, default 1e-6. In barrier mode, convergence also requires
        ``gap <= duality_gap_tolerance`` (see the module Stopping rule). Penalty mode ignores it.
    penalty_function : PenaltyFunction
        Inequality penalty of penalty mode. The function receives residuals with shape
        ``(n_samples, n_constraints)`` and returns nonnegative values or positive infinity with
        the same shape. The default is :func:`squared_inequality_penalty`.
    barrier_function : PenaltyFunction
        Inequality barrier of barrier mode. The function receives residuals with shape
        ``(n_samples, n_constraints)`` and returns values with the same shape: finite for
        strictly negative residuals and positive infinity outside the interior. The default is
        :func:`logarithmic_barrier`; :func:`inverse_barrier` is the other provided barrier.
    equality_penalty_function : PenaltyFunction
        Equality penalty of both modes. The function receives residuals with shape
        ``(n_samples, n_constraints)`` and returns nonnegative values or positive infinity with
        the same shape. The default is :func:`squared_equality_penalty`. The method adds
        ``sum(P_e(h)) / factor``. Pass extra settings with a closure or ``functools.partial``.
        A function that returns zeros removes the equality term.
    rng : Generator | int | None
        Random generator of the default inner :func:`differential_evolution`: a NumPy Generator,
        a nonnegative integer seed, or None for fresh operating-system entropy. Default 0, so a
        rerun repeats its results. One outer invocation makes one generator, which advances across
        its inner solves. Another ``base_optimizer`` does not read this option.
    update : Callable[[float, float, int], float] | None
        Custom function computing the next penalty factor from
        ``(initial_factor, current_factor, iteration)``, used in place
        of the default update rule when supplied.
    stop_callback : StopCallback | None
        Optional callback called after each iteration. A true return value requests termination.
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
    stationarity: StationarityOptions = field(default_factory=StationarityOptions)

    def __post_init__(self) -> None:
        """Validate the initial penalty divisor, outer limits, and supplied policies.

        The method requires a positive finite factor, nonnegative objective-change and duality-gap
        tolerances, and callable penalty, barrier, and equality-penalty functions.
        The divisor controls violation strength.
        Final verification separately checks feasibility and stationarity.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`PenaltyOptions`.

        Returns
        -------
        None
            The method validates and initializes this PenaltyOptions instance in place. It returns
            no value.

        Raises
        ------
        TypeError
            If integer controls, policy objects, or supplied callbacks have incompatible types.
        ValueError
            If counts, the penalty factor, or a tolerance violate their declared limits.
        """
        _normalize_real_fields(self)
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy")
        if not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions")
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
    """Record one outer endpoint and its inner optimization result.

    The record stores the original evaluator scalar and actual constraint residuals. inner_result
    preserves the transformed subproblem's objective and termination evidence. These values differ
    because the inner objective contains additional penalty or barrier terms.

    Attributes
    ----------
    inner_result : OptimizationResult | None
        Validated inner result used to select the accepted outer candidate. None when
        ``PenaltyOptions.retain_inner_results`` is False.
    penalty_factor : float
        Factor of this subproblem: the penalty divisor and the barrier multiplier.
    duality_gap : float | None
        Barrier-mode duality gap at ``point`` (positive infinity when an inequality residual is
        not negative); None in penalty mode.
    """

    inner_result: OptimizationResult | None
    penalty_factor: float
    duality_gap: float | None = None


def penalty_factor_update(initial_penalty: float, current_penalty: float, iteration: int) -> float:
    """Return half the current positive finite penalty factor.

    This default policy ignores initial_penalty and iteration. The function keeps those arguments
    for custom state-dependent update callbacks with the same interface. Halving the denominator
    strengthens squared penalties and weakens the logarithmic inequality barrier.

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
    points: FloatArray, *, evaluator: ObjectiveEvaluator
) -> FloatArray | PenalizedObjectiveValues:
    """Return scalar objectives for one fixed-factor penalty or barrier batch.

    The function evaluates the merit of each design row with an :class:`ObjectiveEvaluator` whose
    :class:`EvaluationOptions` hold the factor of the current outer iteration and the selected
    penalty or barrier. Fixed factor state gives the inner solver one unchanged transformed
    objective. The function marks batches containing positive infinity with
    PenalizedObjectiveValues. This marker preserves barrier rejection without allowing non-finite
    raw model outputs. Floating-point overflow of a large penalty, or of its quotient by a small
    factor, also gives positive infinity and the same marker. The marker alone therefore does not
    prove a barrier.

    For a row with base value f, inequality residuals c, equality residuals h, and factor mu,
    penalty mode returns ``f + (sum(P(c)) + sum(P_e(h))) / mu``. Barrier mode returns
    ``f + mu * sum(B(c)) + sum(P_e(h)) / mu``. Here P is the penalty function, B is the barrier
    function, and P_e is the equality penalty function (``h**2`` by default). The default
    barrier ``-log(-c)`` is infinite for ``c >= 0`` and negative for ``c < -1``.

    Parameters
    ----------
    points : FloatArray
        Design rows, shape (n_samples, n_variables).
    evaluator : ObjectiveEvaluator
        Evaluator of the problem with every constraint source and the penalty policy of the
        current outer iteration.

    Returns
    -------
    FloatArray | PenalizedObjectiveValues
        Transformed objective per row, shape (n_samples,). A batch with any positive infinite
        value, from the barrier or from overflow, is wrapped in ``PenalizedObjectiveValues``.

    Raises
    ------
    ValueError
        The evaluator rejects its callback outputs, or the merit contains NaN or negative
        infinity.
    """

    values = evaluator.values(as_float_array(points, name="points"))
    if np.any(np.isposinf(values)):
        return PenalizedObjectiveValues(values)
    return values


def _barrier_multiplier_estimates(
    inequality: FloatArray, factor: float, barrier_function: PenaltyFunction
) -> FloatArray:
    """Estimate the inequality multipliers ``lambda = factor * B'(g)`` of a barrier design.

    The function returns one estimate per strictly negative inequality residual g. The term
    ``B'(g) * (-g)`` equals ``-dB / dlog(-g)``. A central difference in ``log(-g)`` with offset
    1e-3 estimates it inside the barrier domain, and dividing by ``-g`` gives ``B'(g)``. The
    difference is exact for the natural-log barrier, where each term ``B'(g) * (-g)`` is one. For
    the inverse barrier its relative error is about 2e-7. At a barrier subproblem minimizer,
    stationarity makes these values the multipliers of the inequalities.

    Parameters
    ----------
    inequality : FloatArray
        Strictly negative inequality residuals of one design, shape (1, n_inequalities).
    factor : float
        Positive barrier factor of the subproblem.
    barrier_function : PenaltyFunction
        Elementwise barrier of the subproblem.

    Returns
    -------
    FloatArray
        Nonnegative multiplier estimates, shape (n_inequalities,).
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
    """Bound the objective excess of a barrier subproblem result by its duality gap.

    The function returns ``sum(lambda * (-g)) = factor * sum(B'(g) * (-g))`` over every inequality
    residual g at one design, with the multiplier estimates lambda of
    :func:`_barrier_multiplier_estimates`. It returns positive infinity when a residual is not
    negative, and zero for empty residuals.

    Parameters
    ----------
    inequality : FloatArray
        Inequality residuals of one design, shape (1, n_inequalities).
    factor : float
        Positive barrier factor of the subproblem.
    barrier_function : PenaltyFunction
        Elementwise barrier of the subproblem.

    Returns
    -------
    float
        Nonnegative duality gap, or positive infinity.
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
    """Solve bounded transformed subproblems and update their penalty factor.

    The method needs one continuous initial point, configured constraints, and the selected scalar
    base optimizer. It validates returned inner designs against shape, finiteness, and bounds. It
    retains the original evaluator objective and actual residuals at each outer endpoint. It
    returns counts and inner termination evidence. Default factor updates strengthen violations;
    feasibility, the barrier-mode duality gap, and final stationarity separately qualify
    stagnation convergence. The stationarity check searches linearized feasible directions for
    significant first-order objective decrease.

    An inner STOPPED or NUMERICAL_ERROR status stops the outer loop with that status, because a
    design from a failed inner solve is not evidence for outer convergence. A stop request comes
    first: when ``options.stop_callback`` returns true for the completed outer record, or the
    inner result is STOPPED, the status is STOPPED. Other inner statuses, such as MAX_ITERATIONS,
    MAX_EVALUATIONS, STALLED, or NO_FEASIBLE_STEP, do not stop the outer loop. An inexact inner
    solve at its own limit is acceptable for penalty continuation, and the outer criteria judge
    its design. The exception is a denial by the problem
    ``evaluation_budget`` inside the inner solve. The subproblem objective records that denial, so
    the outer loop stops with MAX_EVALUATIONS at its last accepted design, also when the inner
    optimizer caught the denial and returned a result.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem containing the objective, constraints, bounds, and initial design. Outward
        infinite bounds need a base optimizer that accepts them, for example ``quasi_newton``.
    base_optimizer : BaseOptimizer, default=differential_evolution
        Scalar optimizer applied to each penalized or barrier subproblem. The default needs finite
        bounds.
    options : PenaltyOptions | None
        Initial penalty factor, outer budget, tolerances, penalty, barrier, and equality-penalty
        functions, factor update, stop callback, and the random generator of the default inner
        method. If omitted, the method uses :class:`PenaltyOptions` defaults.
    barrier : bool
        When true, the method uses ``options.barrier_function`` for the inequalities (natural-log
        barrier by default). Otherwise it uses ``options.penalty_function`` (squared positive
        residual by default). Both modes add the equality penalty ``sum(P_e(h)) / factor`` of
        ``options.equality_penalty_function`` (squared residual by default).
        Barrier mode requires ``base_optimizer.supports_infinite_objective`` to be true.
        :func:`differential_evolution` and :func:`genetic_algorithm` set this attribute. A
        wrapper does not inherit it: set it on a ``functools.partial`` object or other wrapper
        that you pass.
        A solver without the attribute is rejected before model evaluation.

    gradient_function : GradientFunction | None
        Optional ``(scalar, copied_point) -> gradient`` callback for final
        stationarity. The callback differentiates the original evaluator scalar, not the inner
        penalty or barrier objective. It returns one finite real component per variable;
        the method flattens the result to shape ``(n_variables,)``.
    jacobian_function : JacobianFunction | None
        Optional ``(problem, copied_point) -> (inequality, equality)`` callback
        for final stationarity. The callback returns finite real Jacobians with one actual
        residual per row and one variable per column. An absent family has
        shape ``(0, n_variables)``. If either provider is omitted, final
        verification uses bound-aware finite differences under derivative_policy.

    Returns
    -------
    ConstrainedOptimizationResult
        Returned design, objective, residuals, status, and evaluation counts.
        The result includes retained :class:`PenaltyIteration` records for outer iterations. The
        status is CONVERGED when the objective change, feasibility, and in barrier mode the
        duality gap pass, and then the final stationarity check passes. It is STALLED when that
        check fails. STOPPED or NUMERICAL_ERROR comes from the inner result or the stop
        callback. The other statuses are MAX_ITERATIONS and MAX_EVALUATIONS. MAX_EVALUATIONS
        means that the evaluation budget denied a batch, also one inside an inner solve or the
        stationarity check. A budget stop keeps the last accepted outer design; the interrupted
        subproblem has no record. A denied initial evaluation gives the initial design, a NaN
        objective, and ``final_constraints=None``.

    Notes
    -----
    The default base optimizer, differential evolution, needs no derivatives and tolerates
    rugged or discontinuous subproblems. It costs many objective evaluations and solves each
    subproblem only approximately. On the smooth problem ``min x**2 + y**2`` subject to
    ``x + y >= 1``, the default run evaluates the objective tens of thousands of times and ends
    near, but not at, the optimum (0.5, 0.5). The final stationarity check then reports
    ``stalled``. With ``base_optimizer=quasi_newton``, the same problem converges to within
    1e-6 with far fewer evaluations. For smooth problems, pass a gradient-based base optimizer.
    Penalty mode needs at least two outer solves. Barrier mode needs ``factor <= 1e-6 / m`` for
    m natural-log barrier terms. This is about 20 halvings from factor 1 for one inequality.
    Barrier runs can therefore cost up to about 20 times more inner solves than a stop on
    objective change alone. The tradeoff buys a truthful convergence signal.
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
        ),
        initial_rng_state=initial_rng_state,
    )
