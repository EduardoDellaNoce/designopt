# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Apply the workflow options of ``solve`` around one selected solver.

``solve`` calls these workflows when a caller requests evaluation logging, feasible-start recovery,
best-feasible selection, or a refinement phase. Each workflow runs the selected solver unchanged
and adds one policy before or after it:

- Evaluation logging wraps the objective and constraint callbacks with call recorders.
- Feasible-start recovery minimizes the nonlinear constraint violation before the main solver
  starts. It keeps the linear constraints as hard requirements.
- Best-feasible selection compares the start, the retained history, and the final design.
  When it returns an earlier design, the status describes that design and ``solver_status`` keeps
  the termination of the solver run.
- Refinement starts a second scalar solver from the design that the first solver returns.
- A returned-design tolerance judges every returned design of the workflow with one residual
  tolerance.
- A constraint back-off solves a tightened problem, whose inequalities and bounds move inward,
  and judges the returned design against the original constraints.

Evaluation logs only record callback calls. They do not change the returned design or the counts.
When a workflow returns, ``solve`` gives its retained phase and recovery results the caller's
callbacks (:func:`_with_caller_callbacks`), so later inspection does not charge the finished run.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, as_float_array
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.adapters import (
    ScipyDifferentialEvolutionOptions,
    ScipyMinimizeOptions,
    scipy_differential_evolution,
    scipy_minimize,
)
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.methods.pattern_search import PatternSearchResult
from designoptpy.point.options import FeasibleStartOptions
from designoptpy.point.problem import (
    DEFAULT_CONSTRAINT_TOLERANCE,
    Bounds,
    ConstraintValues,
    NonlinearConstraints,
    OptimizationProblem,
    _as_real_scalar,
    _normalize_constraint_output,
    as_points,
)
from designoptpy.point.results import (
    ConstrainedOptimizationResult,
    EvaluationBudgetExceededError,
    EvaluationCounts,
    GradientIteration,
    GradientOptimizationResult,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
    PopulationOptimizationResult,
    SequentialOptimizationResult,
)
from designoptpy.point.workflow_logging import (
    ConstraintLogger,
    ObjectiveLogger,
    _merge_logs,
)


def nonlinear_constraint_violation(
    points: ArrayLike,
    constraints: NonlinearConstraints,
    *,
    equality_residual_weight: float = 1.0,
) -> FloatArray:
    """Return the positive inequality violation plus the weighted squared equality violation.

    For every design row, the function evaluates the nonlinear constraints once and returns
    ``sum(max(c, 0)) + w * sum(h**2)``. Here ``c`` are the inequality residuals (satisfied when
    ``c <= 0``), ``h`` are the equality residuals (satisfied when ``h = 0``), and
    ``w = equality_residual_weight``. A satisfied inequality adds zero. An equality adds its
    squared deviation of either sign. An empty constraint group adds zero.

    Theory: for ``w > 0`` the measure is zero exactly when every inequality and every equality
    holds with zero tolerance. The linear inequality term keeps a large violation large, and the
    squared equality term is smooth at ``h = 0``. The weight sets the exchange rate between the
    two groups, so normalize the residuals of each group before you choose it. ``w = 0`` ignores
    the equalities, also those whose square overflows; a zero measure then certifies only the
    inequalities.

    Parameters
    ----------
    points : ArrayLike
        Design points with one sample per row to evaluate, shape (n_samples, n_variables), or
        one design vector.
    constraints : NonlinearConstraints
        Constraint provider whose evaluate method calculates residuals for the supplied design rows.
    equality_residual_weight : float
        Finite nonnegative multiplier ``w`` of the sum of squared equality residuals; default 1.

    Returns
    -------
    ndarray of shape (n_samples,)
        Nonnegative violation measure of each sample. Finite residuals give a finite value
        unless the sum overflows; an overflow gives positive infinity.

    Raises
    ------
    ValueError
        ``equality_residual_weight`` is negative, NaN, or infinite.
    """

    if not np.isfinite(equality_residual_weight) or equality_residual_weight < 0.0:
        raise ValueError("equality_residual_weight must be finite and nonnegative.")
    return _violation_measure(constraints.evaluate(points), equality_residual_weight)


def _violation_measure(values: ConstraintValues, equality_residual_weight: float) -> FloatArray:
    """Return positive inequality residuals plus weighted squared equality residuals per row.

    This is the one violation measure of the workflows. :func:`nonlinear_constraint_violation`
    and feasible-start recovery apply it to the nonlinear residuals; recovery keeps the linear
    constraints as hard solver constraints. A satisfied inequality adds zero, and an equality
    adds its squared deviation of either sign. With a positive equality weight, the measure is
    zero exactly at residuals that satisfy every constraint with zero tolerance. A zero weight
    ignores the equalities, so a zero measure then certifies only the inequalities. At a zero
    weight the squares are not formed, so an equality whose square overflows cannot give
    ``0 * inf = NaN``.

    Parameters
    ----------
    values : ConstraintValues
        Evaluated finite residuals, one row per design.
    equality_residual_weight : float
        Finite nonnegative weight of the squared equality residuals.

    Returns
    -------
    ndarray of shape (n_samples,)
        Nonnegative violation of each design row; positive infinity after an overflow.
    """
    inequality = np.sum(np.maximum(values.inequality, 0.0), axis=1)
    if equality_residual_weight == 0.0:
        return np.asarray(inequality, dtype=np.float64)
    equality = equality_residual_weight * np.sum(values.equality**2, axis=1)
    return np.asarray(inequality + equality, dtype=np.float64)


@dataclass(frozen=True, slots=True, eq=False)
class _RecoveryViolation:
    """Objective of feasible-start recovery: the nonlinear constraint violation of a problem.

    For each design row, the record returns the sum of positive nonlinear inequality residuals
    plus ``equality_residual_weight`` times the sum of squared nonlinear equality residuals of
    ``problem`` (:func:`_violation_measure`). A design that satisfies every nonlinear constraint
    gives zero; a problem without nonlinear constraints gives zero everywhere. Recovery minimizes
    this value to move an infeasible start toward the feasible set.

    The linear constraints are not part of this objective. The recovery problem keeps them as
    hard solver constraints instead, which is the standard phase-one formulation: SLSQP and SciPy
    differential evolution satisfy linear rows exactly, so the objective measures only the
    nonlinear part.

    A module-level callable record replaces a local function, so a recovery result whose problem
    has module-level callbacks can be saved with ``pickle``.

    Attributes
    ----------
    problem : OptimizationProblem
        Problem whose nonlinear constraints define the violation. During a workflow run its
        callbacks are the counted (and possibly logged) callbacks of the run.
    equality_residual_weight : float
        Finite positive weight of the squared equality residuals; default 1. Recovery passes
        ``FeasibleStartOptions.equality_residual_weight``.
    """

    problem: OptimizationProblem
    equality_residual_weight: float = 1.0

    def __call__(self, points: FloatArray) -> FloatArray:
        """Evaluate the nonlinear constraint violation at design rows.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, n_variables), inside the problem dimension.

        Returns
        -------
        ndarray of shape (n_samples,)
            Finite nonnegative violation of each design row; zero without nonlinear constraints.
        """
        if self.problem.constraints is None:
            return np.zeros(as_points(points).shape[0], dtype=np.float64)
        return _violation_measure(
            self.problem.constraints.evaluate(points), self.equality_residual_weight
        )


def backed_off_bounds(
    lower: ArrayLike, upper: ArrayLike, backoff: float
) -> tuple[FloatArray, FloatArray, float]:
    """Return bounds moved inward by a constraint back-off, and the smallest back-off.

    Each coordinate moves inward by its back-off ``s``, with ``d = backoff``:

    - Two finite bounds ``lb < ub``: ``lb + s <= x <= ub - s`` with the relative back-off
      ``s = min(d, 1/2) * (ub - lb)``.
    - One finite bound: ``lb + d <= x`` or ``x <= ub - d``, the absolute back-off ``s = d``.
    - A fixed coordinate (``lb = ub``) and a coordinate without a finite bound stay unchanged.

    The two-sided back-off is computed as ``s = share * ub - share * lb`` with
    ``share = min(d, 1/2)``, then ``lb + s`` and ``ub - s``. This product form cannot overflow
    for finite bounds, while the width ``ub - lb`` could. For ``d >= 1/2``, or when rounding makes
    the moved bounds cross, both bounds become the midpoint ``lb / 2 + ub / 2``. The smallest
    back-off is ``min(d, every two-sided s)``; it is ``d`` without a two-sided coordinate. A zero
    back-off returns copies of the bounds and 0.0.

    Theory: ``solve(constraint_backoff=d)`` solves the problem with these bounds and with each
    inequality moved inward by ``d``, and it accepts that problem within the tolerance
    ``t = s_min / 10`` by default. A design that meets the tightened problem within ``t`` meets
    each original requirement with the margin ``s - t >= 0.9 s``, so a small model error or a
    later rounding cannot make it infeasible. A two-sided bound uses a back-off relative to the
    width, so a narrow coordinate keeps a feasible interval. Tradeoff: the tightened design can
    cost more than a design on the original boundary; to first order, the extra cost is the sum
    of each active back-off times its Lagrange multiplier.

    Parameters
    ----------
    lower, upper : ArrayLike
        Lower and upper bounds, one per design variable, with the rules of ``Bounds``: real,
        not NaN, ``lower <= upper``, and infinite only outward (``-inf`` lower, ``+inf`` upper).
    backoff : float
        Finite nonnegative back-off ``d``, in units of the design variables for one-sided
        bounds and as a fraction of the width for two-sided bounds.

    Returns
    -------
    tightened_lower, tightened_upper : FloatArray
        Moved bounds, shape (n_variables,), with ``tightened_lower <= tightened_upper``.
    smallest_backoff : float
        Smallest back-off ``s_min``, finite and nonnegative.

    Raises
    ------
    ValueError
        ``backoff`` is negative, NaN, or infinite; the bounds have different shapes; or the
        bounds violate the rules of ``Bounds``.

    Examples
    --------
    >>> import numpy as np
    >>> lower, upper, smallest = backed_off_bounds([0.0, -np.inf], [10.0, 5.0], 0.1)
    >>> lower.tolist(), upper.tolist(), smallest
    ([1.0, -inf], [9.0, 4.9], 0.1)
    """
    backoff = _as_real_scalar(backoff, name="constraint_backoff")
    if not np.isfinite(backoff) or backoff < 0.0:
        raise ValueError("constraint_backoff must be finite and nonnegative.")
    lower_values = as_float_array(lower, name="lower").reshape(-1)
    upper_values = as_float_array(upper, name="upper").reshape(-1)
    if lower_values.shape != upper_values.shape:
        raise ValueError("lower and upper bounds must have identical shapes.")
    # NaN, inward infinite, and reversed bounds raise the errors of Bounds.
    Bounds(lower_values, upper_values)
    tightened_lower, tightened_upper = lower_values.copy(), upper_values.copy()
    if backoff == 0.0:
        return tightened_lower, tightened_upper, 0.0
    lower_finite, upper_finite = np.isfinite(lower_values), np.isfinite(upper_values)
    two_sided = lower_finite & upper_finite & (lower_values < upper_values)
    share = min(backoff, 0.5)
    shift = share * upper_values[two_sided] - share * lower_values[two_sided]
    moved_lower = lower_values[two_sided] + shift
    moved_upper = upper_values[two_sided] - shift
    midpoint = lower_values[two_sided] / 2.0 + upper_values[two_sided] / 2.0
    collapse = (backoff >= 0.5) | (moved_lower > moved_upper)
    tightened_lower[two_sided] = np.where(collapse, midpoint, moved_lower)
    tightened_upper[two_sided] = np.where(collapse, midpoint, moved_upper)
    tightened_lower[lower_finite & ~upper_finite] += backoff
    tightened_upper[upper_finite & ~lower_finite] -= backoff
    return tightened_lower, tightened_upper, float(min(backoff, np.min(shift, initial=np.inf)))


@dataclass(frozen=True, slots=True, eq=False)
class _ShiftedInequality:
    """Separate inequality callback moved inward by a constraint back-off: ``c(x) + d``.

    A module-level callable record replaces a local function, so a result whose problem has
    module-level callbacks can be saved with ``pickle``.

    Attributes
    ----------
    callback : Callable[[FloatArray], FloatArray | float]
        Inequality callback ``c``, possibly counted or logged.
    backoff : float
        Finite positive back-off ``d``.
    """

    callback: Callable[[FloatArray], FloatArray | float]
    backoff: float

    def __call__(self, points: FloatArray, /) -> FloatArray:
        """Return ``c(points) + d``.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, n_variables).

        Returns
        -------
        FloatArray
            Shifted finite residuals, shape (n_samples, n_inequalities).
        """
        count = as_points(points).shape[0]
        residuals = _normalize_constraint_output(
            self.callback(points), sample_count=count, name="inequality"
        )
        return residuals + self.backoff


@dataclass(frozen=True, slots=True, eq=False)
class _ShiftedCombined:
    """Combined constraint callback whose inequality group moves inward by a back-off.

    The equality group stays unchanged. A module-level callable record keeps results picklable.

    Attributes
    ----------
    callback : Callable[[FloatArray], tuple[FloatArray | float, FloatArray | float]]
        Combined callback ``(c, h)``, possibly counted or logged.
    backoff : float
        Finite positive back-off ``d``.
    """

    callback: Callable[[FloatArray], tuple[FloatArray | float, FloatArray | float]]
    backoff: float

    def __call__(self, points: FloatArray, /) -> tuple[FloatArray, FloatArray | float]:
        """Return ``(c(points) + d, h(points))``.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, n_variables).

        Returns
        -------
        tuple[FloatArray, FloatArray | float]
            Shifted inequality residuals, shape (n_samples, n_inequalities), and the equality
            output of the callback, unchanged.
        """
        count = as_points(points).shape[0]
        inequality, equality = self.callback(points)
        residuals = _normalize_constraint_output(inequality, sample_count=count, name="inequality")
        return residuals + self.backoff, equality


@dataclass(frozen=True, slots=True)
class _BackedOffConstraints(NonlinearConstraints):
    """Nonlinear constraint source of a tightened problem; it records its back-off chain.

    The inequality callbacks are :class:`_ShiftedInequality` or :class:`_ShiftedCombined`
    wrappers, the equalities are unchanged, and ``tolerance`` is the back-off tolerance. A
    tightened source can be tightened again, for example by a custom solver that calls ``solve``
    with its own back-off inside a tightened phase. The record keeps every tightening, so that
    :func:`_with_caller_callbacks` can rebuild the same tightened source over the caller's
    callbacks.

    Attributes
    ----------
    backoffs : tuple[tuple[float, float], ...]
        One ``(d, tolerance)`` pair per tightening, oldest first: the finite positive back-off
        ``d`` of the inequalities and the acceptance tolerance of that tightened source. Two
        pairs ``(d1, t1), (d2, t2)`` give the inequalities ``(c(x) + d1) + d2 <= 0`` with
        tolerance ``t2``. Copies made with ``dataclasses.replace`` keep the record.
    """

    backoffs: tuple[tuple[float, float], ...] = ()


def _backed_off_constraints(
    source: NonlinearConstraints, backoff: float, tolerance: float
) -> _BackedOffConstraints:
    """Return a nonlinear constraint source whose inequalities move inward by a back-off.

    Parameters
    ----------
    source : NonlinearConstraints
        Constraint source with residuals ``c(x) <= 0`` and ``h(x) = 0``. A tightened source
        passes its back-off chain on.
    backoff : float
        Finite positive back-off ``d``.
    tolerance : float
        Finite nonnegative acceptance tolerance of the tightened source.

    Returns
    -------
    _BackedOffConstraints
        Source with ``c(x) + d <= 0``, the unchanged ``h(x) = 0``, and ``tolerance``. Its
        wrappers call the callbacks of ``source``, so counts and logs record the residuals ``c``.
        Its back-off chain is that of ``source`` followed by ``(backoff, tolerance)``.
    """
    previous = source.backoffs if isinstance(source, _BackedOffConstraints) else ()
    return _BackedOffConstraints(
        inequality=None
        if source.inequality is None
        else _ShiftedInequality(source.inequality, backoff),
        equality=source.equality,
        combined=None if source.combined is None else _ShiftedCombined(source.combined, backoff),
        tolerance=tolerance,
        backoffs=(*previous, (backoff, tolerance)),
    )


def _backed_off_problem(
    problem: OptimizationProblem, backoff: float, tolerance: float | None
) -> OptimizationProblem:
    """Return the tightened problem of a constraint back-off.

    The tightened problem has the bounds of :func:`backed_off_bounds`, the start rows clipped
    into them, nonlinear inequalities ``c(x) + d <= 0`` (the separate ``inequality`` callback or
    the inequality part of ``combined``), linear inequalities ``A x <= b - d``, and unchanged
    equalities. Both constraint sources accept residuals within ``tolerance``, by default
    ``s_min / 10`` with the smallest back-off ``s_min``.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem to tighten, with continuous variables.
    backoff : float
        Finite positive back-off ``d``.
    tolerance : float | None
        Acceptance tolerance of the tightened sources, or None for ``s_min / 10``.

    Returns
    -------
    OptimizationProblem
        Tightened copy of ``problem``. Its objective, metadata, and budget are unchanged.
    """
    lower, upper, smallest = backed_off_bounds(problem.bounds.lower, problem.bounds.upper, backoff)
    effective_tolerance = smallest / 10.0 if tolerance is None else tolerance
    constraints = (
        None
        if problem.constraints is None
        else _backed_off_constraints(problem.constraints, backoff, effective_tolerance)
    )
    linear = problem.linear_constraints
    if linear is not None:
        linear = replace(
            linear,
            inequality_rhs=np.asarray(linear.inequality_rhs, dtype=np.float64) - backoff,
            tolerance=effective_tolerance,
        )
    return replace(
        problem,
        bounds=Bounds(lower, upper),
        initial_design=np.clip(problem.initial_design, lower, upper),
        constraints=constraints,
        linear_constraints=linear,
    )


def _caller_constraints(
    retained: NonlinearConstraints | None, caller: NonlinearConstraints | None
) -> NonlinearConstraints | None:
    """Return the caller's constraint source in the form that a retained problem used.

    Parameters
    ----------
    retained : NonlinearConstraints | None
        Constraint source of a retained phase or recovery problem, with counted callbacks.
    caller : NonlinearConstraints | None
        Constraint source of the caller's problem.

    Returns
    -------
    NonlinearConstraints | None
        ``caller`` itself, or, when ``retained`` tightened the caller's source further, those
        further back-offs and tolerances applied to ``caller`` in their order.

    Notes
    -----
    The back-off chain of ``retained`` starts with the chain of the source that its run
    received. Inside a tightened phase that source is itself tightened, so ``caller`` can hold a
    chain too. Only the pairs after that common start are tightenings of ``caller``; the
    function applies them. A chain that does not start with the caller's chain describes a
    source that its run did not derive from ``caller``; the function then applies the whole
    chain.
    """
    if caller is None or not isinstance(retained, _BackedOffConstraints):
        return caller
    known = caller.backoffs if isinstance(caller, _BackedOffConstraints) else ()
    chain = retained.backoffs
    further = chain[len(known) :] if chain[: len(known)] == known else chain
    restored = caller
    for backoff, tolerance in further:
        restored = _backed_off_constraints(restored, backoff, tolerance)
    return restored


def _with_caller_callbacks[R: (OptimizationResult, MultiobjectiveOptimizationResult)](
    result: R, problem: OptimizationProblem
) -> R:
    """Give the retained sub-results of a workflow result the callbacks of the caller's problem.

    During a workflow run, every phase calls counted callbacks. A counted callback is a wrapper
    that counts the rows of each call and enforces the evaluation budget of the run. The
    accounting boundary of the run returns the caller's problem in ``result.problem``. The
    retained sub-results, however, still hold problems with counted callbacks: the
    ``search_result`` and ``refinement_result`` phases of a refinement workflow, and each
    recovery ``feasibility_result``. A later call of such a callback, for example
    ``merit_function`` for a plot, would charge the finished run. After a run that used its whole
    evaluation budget, the call raises ``EvaluationBudgetExceededError``. A counted callback is
    also a local function, so the result could not be saved with ``pickle``.

    This function rebuilds the retained problems from the caller's problem. A phase result keeps
    its own start, bounds, linear constraints, and metadata, and it receives the caller's
    objective and nonlinear constraints. A recovery result receives the violation of the
    caller's constraints as its objective. Designs, values, statuses, histories, logs, and
    counts do not change, because the run is complete.

    A retained problem describes the problem that its solver received. A tightened phase of a
    constraint back-off, and its recovery result, solved the tightened problem: their constraint
    source records the chain of back-offs and back-off tolerances (:class:`_BackedOffConstraints`).
    The rebuild then applies the tightenings that the run added to the caller's constraints
    (:func:`_caller_constraints`), and the phase keeps its tightened bounds and linear rows. The
    top-level result keeps the caller's problem, because its verdict describes the original
    constraints.

    The rebuild is recursive. A custom ``SolverSpec`` solver can itself return a workflow
    result, so a phase can hold its own phases and recovery results; they get the same callbacks.
    This assumes the contract of ``SequentialOptimizationResult``: each phase solves the problem
    of its parent from another start, possibly tightened by a back-off. The workflows already
    assume that a solver result describes the problem that the solver received: they set its
    ``problem`` field to the workflow problem. A custom solver that calls ``solve`` with its own
    back-off inside a tightened phase adds its back-off to the chain of the tightened source that
    it received. Its nested phases are therefore rebuilt with both back-offs, in their order.

    Parameters
    ----------
    result : OptimizationResult | MultiobjectiveOptimizationResult
        Workflow result that the accounting boundary returned.
    problem : OptimizationProblem
        Problem that the caller passed to ``solve``.

    Returns
    -------
    OptimizationResult | MultiobjectiveOptimizationResult
        ``result`` itself when it retains no sub-result, otherwise a copy whose retained
        sub-results call only the caller's callbacks.
    """

    def recovery(retained: OptimizationResult) -> OptimizationResult:
        """Give a retained recovery result the violation of the caller's constraints.

        Parameters
        ----------
        retained : OptimizationResult
            Recovery result whose objective calls the counted constraints of the run.

        Returns
        -------
        OptimizationResult
            Copy whose problem objective is the violation of the caller's constraints with the
            equality weight of the recovery options, so that ``merit_function`` and
            ``objective_value`` use one weight.
        """
        weight = (
            1.0
            if retained.feasibility_options is None
            else retained.feasibility_options.equality_residual_weight
        )
        violation = retained.problem.objective
        # A recovery of a tightened phase measured the tightened constraints.
        constraints = _caller_constraints(
            violation.problem.constraints if isinstance(violation, _RecoveryViolation) else None,
            problem.constraints,
        )
        measured = (
            problem
            if constraints is problem.constraints
            else replace(problem, constraints=constraints)
        )
        return replace(
            retained,
            problem=replace(
                retained.problem,
                objective=_RecoveryViolation(measured, equality_residual_weight=weight),
            ),
        )

    def phase(retained: OptimizationResult) -> OptimizationResult:
        """Give a retained phase result the caller's objective and nonlinear constraints.

        The function then rebuilds the sub-results that the phase itself retains with the same
        rule: its recovery result, and its own phases when the phase is a nested workflow
        result.

        Parameters
        ----------
        retained : OptimizationResult
            Search or refinement phase result whose problem holds counted callbacks.

        Returns
        -------
        OptimizationResult
            Copy whose problem, recovery result, and nested phases hold only the caller's
            callbacks.
        """
        restored = replace(
            retained,
            problem=replace(
                retained.problem,
                objective=problem.objective,
                constraints=_caller_constraints(retained.problem.constraints, problem.constraints),
            ),
        )
        return _with_caller_callbacks(restored, problem)

    if result.feasibility_result is not None:
        result = replace(result, feasibility_result=recovery(result.feasibility_result))
    if isinstance(result, SequentialOptimizationResult):
        result = replace(
            result,
            search_result=phase(result.search_result),
            refinement_result=phase(result.refinement_result),
        )
    return result


def _run_scalar_workflow(
    problem: OptimizationProblem,
    run: Callable[[OptimizationProblem], OptimizationResult],
    *,
    log_evaluations: bool,
    log_history_limit: int | None,
    feasible_start: FeasibleStartOptions | None,
    return_best_feasible: bool,
    reuse_history_residuals: bool = True,
    recovery_generator: np.random.Generator | None,
    evaluation_policy: EvaluationOptions,
    return_constraint_tolerance: float | None = None,
    constraint_backoff: float = 0.0,
    backoff_tolerance: float | None = None,
) -> OptimizationResult:
    """Run one scalar solver with the requested logging, recovery, and selection policies.

    Without recovery, selection, a returned-design tolerance, and a back-off, the function wraps
    only the callbacks with loggers and calls the solver. The solver counts its own callback work
    at the logged callbacks. The loggers keep the callback layout: each logged callback runs its
    user callback once per call. Thus the counts equal the user-callback rows, and a logged run
    reports the same design and counts as a plain solver call. Otherwise the function counts
    recovery, the main solve, selection, and the final check as one solver call (the policy
    path).

    Parameters
    ----------
    problem : OptimizationProblem
        Caller's problem.
    run : Callable[[OptimizationProblem], OptimizationResult]
        Bundled or custom scalar solver with its options bound.
    log_evaluations : bool
        True retains every objective and nonlinear constraint callback call.
    log_history_limit : int | None
        Nonnegative cap on the retained calls of each log, or None for no cap.
    feasible_start : FeasibleStartOptions | None
        Recovery settings, or None to skip recovery.
    return_best_feasible : bool
        True selects the best feasible retained design after the solve.
    reuse_history_residuals : bool
        True (default) lets the best-feasible selection reuse the constraint residuals that
        gradient-method history records hold; False evaluates every candidate again.
    recovery_generator : np.random.Generator | None
        Shared random generator for integer recovery, or None.
    evaluation_policy : EvaluationOptions
        Merit policy of the solver options: their ``evaluation`` field, or the default policy
        when the options have none. A result that records no policy (a custom solver) receives
        it, as the final check of a direct solver call records it.
    return_constraint_tolerance : float | None
        Residual tolerance of the returned-design decisions, or None (default) for the source
        tolerances. A value selects the policy path, whose accounting boundary judges the
        returned design with it.
    constraint_backoff : float
        Finite nonnegative back-off; default 0.0 (no tightening). A positive value selects the
        policy path, which solves the tightened problem (:func:`_backed_off_problem`).
    backoff_tolerance : float | None
        Tolerance of the tightened problem, or None (default) for ``s_min / 10``.

    Returns
    -------
    OptimizationResult
        Solver result with ``problem`` set to the caller's problem and the requested logs.
    """
    if (
        feasible_start is None
        and not return_best_feasible
        and return_constraint_tolerance is None
        and constraint_backoff == 0.0
    ):
        logged, objective_logger, constraint_logger = _logged_problem(
            problem, enabled=log_evaluations, history_limit=log_history_limit
        )
        result = run(logged)
        return replace(
            result,
            problem=problem,
            objective_log=None if objective_logger is None else objective_logger.history,
            constraint_log=None if constraint_logger is None else constraint_logger.history,
            evaluation_options=_recorded_policy(result, evaluation_policy),
        )
    return _run_scalar_policies(
        problem,
        run,
        log_evaluations=log_evaluations,
        log_history_limit=log_history_limit,
        feasible_start=feasible_start,
        return_best_feasible=return_best_feasible,
        reuse_history_residuals=reuse_history_residuals,
        recovery_generator=recovery_generator,
        evaluation_policy=evaluation_policy,
        return_constraint_tolerance=return_constraint_tolerance,
        constraint_backoff=constraint_backoff,
        backoff_tolerance=backoff_tolerance,
    )


def _recorded_policy(
    result: OptimizationResult, evaluation_policy: EvaluationOptions
) -> EvaluationOptions:
    """Return the merit policy that a phase result records, or the policy of its options.

    Parameters
    ----------
    result : OptimizationResult
        Result of one solver call.
    evaluation_policy : EvaluationOptions
        Merit policy of the solver options.

    Returns
    -------
    EvaluationOptions
        ``result.evaluation_options`` when the solver recorded it, else ``evaluation_policy``.
    """
    return evaluation_policy if result.evaluation_options is None else result.evaluation_options


@account_evaluations
def _run_scalar_policies(
    problem: OptimizationProblem,
    run: Callable[[OptimizationProblem], OptimizationResult],
    *,
    log_evaluations: bool,
    log_history_limit: int | None,
    feasible_start: FeasibleStartOptions | None,
    return_best_feasible: bool,
    reuse_history_residuals: bool = True,
    recovery_generator: np.random.Generator | None,
    evaluation_policy: EvaluationOptions,
    return_constraint_tolerance: float | None = None,
    constraint_backoff: float = 0.0,
    backoff_tolerance: float | None = None,
) -> OptimizationResult:
    """Recover a feasible start, run the solver, and select the best retained feasible design.

    The accounting decorator counts every callback row of these steps and qualifies the returned
    design, with ``return_constraint_tolerance`` when it is set (the decorator reads the keyword).
    The loggers wrap the counted callbacks inside this call. Thus the logs record the
    recovery and main-solver calls but not the selection and final-check calls.
    Recovery evidence stays on the result. ``feasible_start=None`` skips recovery.

    With a positive ``constraint_backoff``, recovery, the solver, and the best-feasible selection
    run on the tightened problem (:func:`_backed_off_problem`). The shift wraps the counted and
    logged callbacks, so counts and logs record the original residuals ``c``. The accounting
    decorator also reads ``constraint_backoff``: the records of the result describe the
    tightened problem, so it ignores them and judges the returned design with one counted query
    of the original constraints.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with counted callbacks, supplied by the accounting decorator.
    run : Callable[[OptimizationProblem], OptimizationResult]
        Bundled or custom scalar solver with its options bound.
    log_evaluations : bool
        True retains every objective and nonlinear constraint callback call.
    log_history_limit : int | None
        Nonnegative cap on the retained calls of each log, or None for no cap.
    feasible_start : FeasibleStartOptions | None
        Recovery settings, or None to skip recovery.
    return_best_feasible : bool
        True selects the best feasible retained design after the solve.
    reuse_history_residuals : bool
        True (default) lets the best-feasible selection reuse the constraint residuals that
        gradient-method history records hold; False evaluates every candidate again.
    recovery_generator : np.random.Generator | None
        Shared random generator for integer recovery, or None.
    evaluation_policy : EvaluationOptions
        Merit policy of the solver options: their ``evaluation`` field, or the default policy
        when the options have none. A result that records no policy (a custom solver) receives
        it, as the final check of a direct solver call records it.
    return_constraint_tolerance : float | None
        Residual tolerance of the best-feasible candidates and of the final check, or None
        (default) for the source tolerances. Recovery keeps the source tolerances. With a
        back-off, the selection judges the tightened problem with its own tolerance instead.
    constraint_backoff : float
        Finite nonnegative back-off; default 0.0 (no tightening).
    backoff_tolerance : float | None
        Tolerance of the tightened problem, or None (default) for ``s_min / 10``.

    Returns
    -------
    OptimizationResult
        Solver result with logs, recovery evidence in ``feasibility_result``, and, after a
        selection, status BEST_FEASIBLE_SELECTED with ``success`` False.
    """
    prepared, objective_logger, constraint_logger = _logged_problem(
        problem, enabled=log_evaluations, history_limit=log_history_limit
    )
    selection_problem = problem
    selection_tolerance = return_constraint_tolerance
    if constraint_backoff > 0.0:
        # The shift wraps the counted (and logged) callbacks, so the logs keep the residuals c.
        prepared = _backed_off_problem(prepared, constraint_backoff, backoff_tolerance)
        selection_problem = _backed_off_problem(problem, constraint_backoff, backoff_tolerance)
        selection_tolerance = None
    feasibility: OptimizationResult | None = None
    if feasible_start is not None:
        prepared, feasibility = _find_feasible_initial(
            prepared, options=feasible_start, generator=recovery_generator
        )
    solved = run(prepared)
    result = replace(
        solved,
        problem=problem,
        objective_log=None if objective_logger is None else objective_logger.history,
        constraint_log=None if constraint_logger is None else constraint_logger.history,
        feasibility_result=feasibility,
        feasibility_options=None if feasibility is None else feasibility.feasibility_options,
        evaluation_options=_recorded_policy(solved, evaluation_policy),
    )
    if not return_best_feasible:
        return result
    return _return_best_feasible(
        selection_problem,
        result,
        reuse_history_residuals=reuse_history_residuals,
        tolerance=selection_tolerance,
    )


@account_evaluations
def _run_sequential_workflow(
    problem: OptimizationProblem,
    search_run: Callable[[OptimizationProblem], OptimizationResult],
    refinement_run: Callable[[OptimizationProblem], OptimizationResult],
    *,
    log_evaluations: bool,
    log_history_limit: int | None,
    feasible_start: FeasibleStartOptions | None,
    return_best_feasible: bool,
    reuse_history_residuals: bool = True,
    search_generator: np.random.Generator | None,
    refinement_generator: np.random.Generator | None,
    search_policy: EvaluationOptions,
    refinement_policy: EvaluationOptions,
    return_constraint_tolerance: float | None = None,
    refinement_backoff: float = 0.0,
    backoff_tolerance: float | None = None,
) -> SequentialOptimizationResult:
    """Run a search solver, then refine its returned design with a second scalar solver.

    The function applies the same workflow policies to both phases. The refinement phase starts
    from the design that the search phase returns. The function retains both phase results and
    merges the derivative and subproblem counts and the callback logs. The accounting decorator
    of this function fills the callback row and batch counts, because it observes every row of
    both phases.

    The top-level design, objective, status, ``solver_status``, ``success``, message, and
    ``evaluation_options`` come from one phase, which ``returned_phase`` names. The rule of
    :func:`_refinement_is_returned` selects it from the final checks of the two phases: the
    refinement design is returned only when it qualifies and costs no more than a qualified
    search design. Both phases are judged with one acceptance rule: the constraint tolerances of
    the problem, or ``return_constraint_tolerance`` when it is set. Without that value, a phase
    whose solver reports its final check costs the selection no callback row. With it, each phase
    runs on the policy path, whose accounting boundary judges the phase design with the value:
    a sampling or Bayesian phase reads its selected row, and under a finite budget a phase reuses
    its own record or matching verified observations; otherwise the check costs one counted
    constraint query. A phase whose custom solver leaves ``feasible`` unset
    is checked at its design: each nonlinear constraint callback evaluates that design once, and
    linear rows and bounds cost no callback row. The workflow counts these rows, and an
    evaluation budget limits them like any other row. A refinement that fails
    or ends at a costlier design therefore cannot replace a better qualified search design.
    The top-level merit of the returned phase matches its ``objective_value``.
    The combined result offsets refinement history identifiers by completed search iterations.
    Each phase result keeps its original history identifiers, including sparse retained records.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with counted callbacks, supplied by the accounting decorator.
    search_run, refinement_run : Callable[[OptimizationProblem], OptimizationResult]
        Search and refinement solvers with their options bound.
    log_evaluations : bool
        True retains every objective and nonlinear constraint callback call.
    log_history_limit : int | None
        Nonnegative cap on the retained calls of each log, or None for no cap.
    feasible_start : FeasibleStartOptions | None
        Recovery settings, or None to skip recovery.
    return_best_feasible : bool
        True applies best-feasible selection to each phase.
    reuse_history_residuals : bool
        True (default) lets the best-feasible selection reuse the constraint residuals that
        gradient-method history records hold; False evaluates every candidate again.
    search_generator, refinement_generator : np.random.Generator | None
        Shared random generators of the two phases, used for integer recovery, or None.
    search_policy, refinement_policy : EvaluationOptions
        Merit policies of the phase options (their ``evaluation`` field, or the default
        policy when the options have none). A phase result that records no policy receives
        this policy, as the final check of a direct solver call would record it, so the
        selection compares the phases on their configured policies.
    return_constraint_tolerance : float | None
        Residual tolerance of both phase verdicts, of the best-feasible candidates of both
        phases, and of the final check of the returned design, or None (default) for the source
        tolerances.
    refinement_backoff : float
        Constraint back-off of the refinement phase only; default 0.0 (no tightening). The
        refinement phase then solves the tightened problem, and its own accounting boundary
        judges its design with one counted query of the original constraints, which is its
        verdict in the phase selection. The accounting decorator of this function reads the
        keyword: under a finite budget, a returned refinement design keeps the verdict of that
        query, so the tightened phase costs one query. The keyword is not named
        ``constraint_backoff``, because the combined result holds no record of the tightened
        problem, so the decorator keeps its ordinary evidence rules for every other case.
    backoff_tolerance : float | None
        Tolerance of the tightened refinement problem, or None (default) for ``s_min / 10``.

    Returns
    -------
    SequentialOptimizationResult
        Combined result with both phase results and ``returned_phase``. Iterations, gradient
        counts, Hessian counts, subproblem counts, histories, and logs cover both phases.
        Gradient and Hessian counts are the sums of the phases, or None when either phase
        reports them as unavailable.
    """
    search = _run_scalar_workflow(
        problem,
        search_run,
        log_evaluations=log_evaluations,
        log_history_limit=log_history_limit,
        feasible_start=feasible_start,
        return_best_feasible=return_best_feasible,
        reuse_history_residuals=reuse_history_residuals,
        recovery_generator=search_generator,
        evaluation_policy=search_policy,
        return_constraint_tolerance=return_constraint_tolerance,
    )
    refinement = _run_scalar_workflow(
        _problem_with_initial(problem, search.point),
        refinement_run,
        log_evaluations=log_evaluations,
        log_history_limit=log_history_limit,
        feasible_start=feasible_start,
        return_best_feasible=return_best_feasible,
        reuse_history_residuals=reuse_history_residuals,
        recovery_generator=refinement_generator,
        evaluation_policy=refinement_policy,
        return_constraint_tolerance=return_constraint_tolerance,
        constraint_backoff=refinement_backoff,
        backoff_tolerance=backoff_tolerance,
    )
    if refinement_backoff > 0.0:
        # The refinement solver received the tightened problem, so its result describes it.
        refinement = replace(
            refinement,
            problem=_backed_off_problem(refinement.problem, refinement_backoff, backoff_tolerance),
        )
    refinement_is_returned = _refinement_is_returned(
        search,
        refinement,
        search_feasible=_phase_feasible(problem, search, return_constraint_tolerance),
        refinement_feasible=_phase_feasible(problem, refinement, return_constraint_tolerance),
        search_policy=_recorded_policy(search, search_policy),
        refinement_policy=_recorded_policy(refinement, refinement_policy),
    )
    returned = refinement if refinement_is_returned else search
    return SequentialOptimizationResult(
        problem=problem,
        point=returned.point.copy(),
        objective_value=returned.objective_value,
        status=returned.status,
        solver_status=returned.solver_status,
        success=returned.success,
        message=returned.message,
        n_iterations=search.n_iterations + refinement.n_iterations,
        # The accounting decorator replaces the row and batch counts with the rows it observed.
        counts=EvaluationCounts(
            gradient=_sum_available_counts(search.counts.gradient, refinement.counts.gradient),
            hessian=_sum_available_counts(search.counts.hessian, refinement.counts.hessian),
            subproblems=search.counts.subproblems + refinement.counts.subproblems,
        ),
        initial_point=search.initial_point.copy(),
        initial_objective_value=search.initial_objective_value,
        history=(
            *search.history,
            *(
                replace(item, iteration=search.n_iterations + item.iteration)
                for item in refinement.history
            ),
        ),
        objective_log=_merge_logs(
            search.objective_log, refinement.objective_log, history_limit=log_history_limit
        ),
        constraint_log=_merge_logs(
            search.constraint_log, refinement.constraint_log, history_limit=log_history_limit
        ),
        evaluation_options=returned.evaluation_options,
        search_result=search,
        refinement_result=refinement,
        returned_phase="refinement" if returned is refinement else "search",
    )


def _phase_feasible(
    problem: OptimizationProblem, result: OptimizationResult, tolerance: float | None = None
) -> bool | None:
    """Return the final-check verdict of one phase result, checking it when the solver did not.

    A bundled solver reports ``feasible`` itself. With a returned-design tolerance, the phase ran
    on the policy path, so its accounting boundary already judged it with that tolerance. A
    custom solver can leave it None, because the
    workflow boundary makes the final check only after the phase selection. This function then
    makes the same check at the phase design: the design lies in the domain, and every
    constraint residual meets its tolerance. Each nonlinear constraint callback evaluates the
    design once, and the workflow counts these rows; linear rows cost no callback row.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem of the workflow, with counted callbacks.
    result : OptimizationResult
        Result of one phase.
    tolerance : float | None
        Residual tolerance of the check, or None (default) for the source tolerances.

    Returns
    -------
    bool | None
        ``result.feasible`` when the solver set it. Otherwise True or False from the check, or
        None when no design was evaluated (a NaN objective) or the budget denied the check.
    """
    if result.feasible is not None:
        return result.feasible
    if np.isnan(result.objective_value):
        return None
    if not bool(problem.domain_contains(result.point)[0]):
        return False
    if not problem.has_constraints:
        return True
    try:
        return bool(problem.evaluate_constraints(result.point).feasible(tolerance)[0])
    except EvaluationBudgetExceededError:
        return None


def _refinement_is_returned(
    search: OptimizationResult,
    refinement: OptimizationResult,
    *,
    search_feasible: bool | None,
    refinement_feasible: bool | None,
    search_policy: EvaluationOptions,
    refinement_policy: EvaluationOptions,
) -> bool:
    """Decide whether a two-phase workflow returns its refinement design or its search design.

    The refinement design is returned only when its final check passed (verdict True) and
    one of these conditions holds:

    - the search design did not pass its final check (verdict False or None);
    - both phases report their objective on the same merit policy (equal effective
      policies), and the refinement objective is at most the search objective;
    - the phases use different merit policies. Their objective values are then on different
      scales, so no cost comparison is made, and the qualified refinement design is returned.

    Otherwise the search design is returned. This includes the case in which neither phase
    passed its final check. Equal costs keep the refinement, the later phase.

    Parameters
    ----------
    search, refinement : OptimizationResult
        Results of the search and refinement phases.
    search_feasible, refinement_feasible : bool | None
        Final-check verdicts of the phases from :func:`_phase_feasible`; None is unavailable.
    search_policy, refinement_policy : EvaluationOptions
        Effective merit policies of the phases: the recorded ``evaluation_options``, or the
        policy of the phase options when the result records none.

    Returns
    -------
    bool
        True when the workflow returns the refinement design.

    Notes
    -----
    A local refinement starts at the search design, so it usually ends at no higher cost. This
    is not guaranteed: a refinement can stop at a worse iterate, or end slightly outside a
    constraint. The final checks of both phases use one rule (the constraint tolerances of the
    problem, or the returned-design tolerance of the workflow), so a design returned by this rule
    passes the same acceptance rule as the design it replaces.
    """
    if refinement_feasible is not True:
        return False
    if search_feasible is not True:
        return True
    if search_policy != refinement_policy:
        return True
    return bool(refinement.objective_value <= search.objective_value)


@account_evaluations
def _run_pareto_workflow(
    problem: OptimizationProblem,
    run: Callable[[OptimizationProblem], MultiobjectiveOptimizationResult],
    *,
    log_evaluations: bool,
    log_history_limit: int | None,
    feasible_start: FeasibleStartOptions | None,
    recovery_generator: np.random.Generator | None,
) -> MultiobjectiveOptimizationResult:
    """Run a Pareto solver with optional callback logs and initial feasibility recovery.

    Recovery checks every initial point and recovers one start if any point is infeasible.
    An initial matrix with shape ``(0, n_variables)`` requests a generated population and skips
    recovery. The solver qualifies the generated archive before return.
    The function keeps the complete nondominated archive because multiple objectives do not define
    one selected optimum. The accounting decorator adds no final check for an archive, so logging
    changes no
    count. Recovery is an attempt, not a feasibility certificate: the Pareto phase starts from its
    returned candidate. Check original residuals separately from the auxiliary recovery result.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with counted callbacks, supplied by the accounting decorator.
    run : Callable[[OptimizationProblem], MultiobjectiveOptimizationResult]
        Pareto solver with its options bound.
    log_evaluations : bool
        True retains every objective and nonlinear constraint callback call.
    log_history_limit : int | None
        Nonnegative cap on the retained calls of each log, or None for no cap.
    feasible_start : FeasibleStartOptions | None
        Recovery settings, or None to skip recovery.
    recovery_generator : np.random.Generator | None
        Shared random generator for integer recovery, or None.

    Returns
    -------
    MultiobjectiveOptimizationResult
        Pareto result with the start used (``initial_feasible_design``), the logs, the recovery
        result, and the recovery objective value in ``constraint_violation_feasible`` (None
        without recovery).
    """
    prepared, objective_logger, constraint_logger = _logged_problem(
        problem, enabled=log_evaluations, history_limit=log_history_limit
    )
    feasibility: OptimizationResult | None = None
    if feasible_start is not None:
        prepared, feasibility = _find_feasible_initial(
            prepared,
            all_initial_points_must_be_feasible=True,
            options=feasible_start,
            generator=recovery_generator,
        )
    return replace(
        run(prepared),
        problem=problem,
        initial_feasible_design=prepared.initial_design.copy(),
        objective_log=None if objective_logger is None else objective_logger.history,
        constraint_log=None if constraint_logger is None else constraint_logger.history,
        constraint_violation_feasible=(
            None if feasibility is None else feasibility.objective_value
        ),
        feasibility_result=feasibility,
    )


def _problem_with_initial(problem: OptimizationProblem, initial: object) -> OptimizationProblem:
    """Return a copy of a problem that starts from another initial design.

    The copy keeps the objective, both constraint sources, bounds, and metadata. It validates the
    new start against the bounds again.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem to copy.
    initial : object
        New finite initial design or starting population inside the bounds.

    Returns
    -------
    OptimizationProblem
        Copy of ``problem`` with ``initial_design`` replaced.
    """

    return replace(problem, initial_design=as_float_array(initial, name="initial_design"))


def _logged_problem(
    problem: OptimizationProblem, *, enabled: bool, history_limit: int | None = None
) -> tuple[OptimizationProblem, ObjectiveLogger | None, ConstraintLogger | None]:
    """Create an instance-local logged view of a problem when requested.

    The function returns the original problem when logging is disabled. Otherwise it creates
    independent objective and nonlinear constraint loggers. The logged constraints keep the
    callback layout of the problem: a combined callback stays combined, and separate inequality
    and equality callbacks stay separate. A solver therefore runs each user callback as often as
    on the original problem. The function keeps affine (linear terms plus a constant) constraints
    as coefficient arithmetic and preserves the nonlinear source tolerance. The logged view of a
    tightened source keeps its back-off chain, so a source tightened over the view records every
    tightening of the problem.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose callbacks to log.
    enabled : bool
        Whether to log; False returns ``problem`` unchanged.
    history_limit : int | None
        Nonnegative cap on the retained calls of each logger; None retains every call.

    Returns
    -------
    tuple[OptimizationProblem, ObjectiveLogger | None, ConstraintLogger | None]
        Logged copy of the problem, its objective logger, and its constraint logger. The
        loggers are None when logging is off; the constraint logger is also None for a
        problem without nonlinear constraints.
    """

    if not enabled:
        return problem, None, None
    objective_logger = ObjectiveLogger(problem.objective, history_limit=history_limit)
    constraint_logger = (
        None
        if problem.constraints is None
        else ConstraintLogger(problem.constraints, history_limit=history_limit)
    )
    constraints = None if constraint_logger is None else constraint_logger.logged_constraints
    if constraints is not None and isinstance(problem.constraints, _BackedOffConstraints):
        # The logger builds a plain source; keep the back-off chain of the tightened source.
        constraints = replace(
            problem.constraints,
            inequality=constraints.inequality,
            equality=constraints.equality,
            combined=constraints.combined,
        )
    logged = replace(problem, objective=objective_logger, constraints=constraints)
    return logged, objective_logger, constraint_logger


def _find_feasible_initial(
    problem: OptimizationProblem,
    *,
    all_initial_points_must_be_feasible: bool = False,
    options: FeasibleStartOptions,
    generator: np.random.Generator | None = None,
) -> tuple[OptimizationProblem, OptimizationResult | None]:
    """Minimize the nonlinear violation when a start exceeds the configured tolerance.

    The function uses an accepted initial row when available under the requested
    initial-population policy. Otherwise it chooses the initial row with the smallest summed
    overall violation: positive inequalities and absolute equalities of every constraint source,
    linear rows included (:meth:`ConstraintValues.total_violation`). From that row, it minimizes
    the nonlinear positive inequalities plus the squared nonlinear equalities, weighted by
    ``options.equality_residual_weight``. It keeps the linear constraints and integer variables
    as hard requirements of the recovery problem. This is the phase-one formulation. The initial
    ranking and the recovery objective therefore use distinct measures.

    Continuous recovery uses Sequential Least Squares Programming (SLSQP). Integer recovery uses
    SciPy differential evolution. Both adapters pass the linear rows to SciPy as constraints.

    The function returns the original constrained problem with the selected recovery point as its
    new start. It also returns the auxiliary violation problem result and its termination
    evidence. That result tests its bound domain and the linear constraints; it does not certify
    the original nonlinear residual constraints. The caller continues from the returned point
    even when recovery stops without finding feasibility.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose initial designs are checked.
    all_initial_points_must_be_feasible : bool
        True (Pareto policy) keeps the initial rows only when all of them are feasible. False
        (scalar policy) starts from the first feasible row when one exists.
    options : FeasibleStartOptions
        Recovery work limits, random generator, and optional row limits.
    generator : np.random.Generator | None
        Workflow generator, used when ``options.rng`` is None.

    Returns
    -------
    problem : OptimizationProblem
        ``problem`` unchanged or with a new start: the first feasible row, or the recovered
        design.
    feasibility_result : OptimizationResult | None
        Result of the recovery solve, or None when no recovery ran. Its objective value is the
        nonnegative nonlinear violation measure (positive nonlinear inequality residuals plus
        weighted squared nonlinear equality residuals) at the recovered design. The measure
        applies no tolerance, so only the original residuals with their source tolerances decide
        feasibility.
    """

    effective_rng = options.rng if options.rng is not None else generator
    controls = replace(options, rng=effective_rng)
    if problem.initial_design.shape[0] == 0:
        return problem, None
    if not problem.has_constraints:
        return problem, None
    initial_values = problem.evaluate_constraints(problem.initial_design)
    acceptance_limits = np.concatenate(
        (
            np.asarray(initial_values.inequality_tolerance).reshape(-1),
            np.asarray(initial_values.equality_tolerance).reshape(-1),
        )
    )
    tolerance = (
        float(np.min(acceptance_limits)) if acceptance_limits.size else DEFAULT_CONSTRAINT_TOLERANCE
    )
    feasible_indices = np.flatnonzero(initial_values.feasible())
    if all_initial_points_must_be_feasible and feasible_indices.size == len(problem.initial_design):
        return problem, None
    if not all_initial_points_must_be_feasible and feasible_indices.size:
        return _problem_with_initial(problem, problem.initial_design[feasible_indices[0]]), None

    # Rank the initial rows by the summed overall violation of every source, linear rows included.
    initial_violation = initial_values.total_violation()
    best_initial = int(np.argmin(initial_violation))
    # Phase one: minimize the nonlinear violation subject to the hard linear and integer rules.
    feasibility_problem = OptimizationProblem(
        objective=_RecoveryViolation(
            problem, equality_residual_weight=controls.equality_residual_weight
        ),
        initial_design=problem.initial_design[best_initial],
        bounds=problem.bounds,
        linear_constraints=problem.linear_constraints,
        integer_variables=problem.integer_variables,
        name="initial_feasibility",
        evaluation_budget=controls.evaluation_budget,
    )
    if problem.has_integer_variables:
        feasibility = scipy_differential_evolution(
            feasibility_problem,
            options=ScipyDifferentialEvolutionOptions(
                rng=effective_rng,
                scipy_options={
                    "maxiter": controls.integer_max_iterations,
                    "popsize": controls.integer_population_size,
                    "polish": controls.integer_polish,
                },
            ),
        )
    else:
        feasibility = scipy_minimize(
            feasibility_problem,
            options=ScipyMinimizeOptions(
                method="SLSQP",
                scipy_options={
                    "maxiter": controls.continuous_max_iterations,
                    "ftol": max(tolerance, 1e-12),
                    "disp": False,
                },
                stationarity=controls.stationarity,
            ),
        )
    feasibility = replace(feasibility, feasibility_options=controls)
    return _problem_with_initial(problem, feasibility.point), feasibility


def _return_best_feasible(
    problem: OptimizationProblem,
    result: OptimizationResult,
    *,
    reuse_history_residuals: bool = True,
    tolerance: float | None = None,
) -> OptimizationResult:
    """Select the best feasible design among the start, retained history, and final result.

    The function compares the scalar objectives of these candidates and checks their constraints
    and domain. A candidate is feasible when its residuals meet their tolerances (the source
    tolerances, or ``tolerance`` when it is set) and it lies in the problem domain: inside the
    bounds, with integer values for the declared integer variables. The function chooses a
    feasible candidate when it improves the result or replaces an infeasible result. The final
    design counts as infeasible when it violates either rule, for
    example a sampling sweep point outside the bounds. The function evaluates the candidate
    constraints in one batch. It reuses those residuals for the final-design check and for the
    residual record of a selected design.

    Residual reuse. The gradient methods (steepest descent, conjugate gradient, quasi-Newton,
    modified Newton, L-BFGS, and trust region) keep in each ``GradientIteration.evaluation`` the
    residuals of the same problem constraints at the record point. With
    ``reuse_history_residuals`` (default True), a record whose evaluation point equals its point
    gives its residuals without a new callback row, and so does the final design when it equals
    the last record point. Only the other candidates, at least the start, enter the batch. The
    stored residuals are used only when their columns and tolerances equal those of the batch;
    otherwise their rows are evaluated too. This reuse is exact reuse of an observation at the
    same design and assumes a deterministic constraint model; False evaluates every candidate
    again, for a model that can change between calls. Records of other solvers hold no residuals
    and enter the batch.

    A selected design gets status BEST_FEASIBLE_SELECTED and success False. The solver did not
    stop at that design, so its termination is not a convergence certificate for it.
    ``solver_status`` keeps the termination of the solver run, for example INFEASIBLE when the
    solver converged to a design that violates the constraints. This separation keeps the backend
    output apart from the returned-design status. A result without selection keeps its status,
    success, and solver status.

    Evaluation logs are observations: they add no candidate and no callback call.
    Thus a logged run returns the same design, objective, and counts as an unlogged run.
    Retained history limits which earlier candidates remain available for selection.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose constraints, bounds, and integer variables define feasibility.
    result : OptimizationResult
        Solver result whose start, retained history, and final design are the candidates.
    reuse_history_residuals : bool
        True (default) reuses the residuals of gradient-method history records at the same
        design; False evaluates every candidate again.
    tolerance : float | None
        Residual tolerance of every candidate, or None (default) for the source tolerances.

    Returns
    -------
    OptimizationResult
        ``result`` unchanged, or a copy with the selected design, its objective value, status
        ``BEST_FEASIBLE_SELECTED``, and ``success`` False. ``solver_status`` keeps the solver
        termination. A selected copy of a :class:`GradientOptimizationResult` has
        ``projected_gradient_norm=None``, because that norm belongs to the solver design; a
        trust-region copy keeps ``final_radius``, which describes the solver run.
    """

    points = [result.initial_point, *(item.point for item in result.history), result.point]
    values = [
        result.initial_objective_value,
        *(item.objective_value for item in result.history),
        result.objective_value,
    ]
    samples = as_points(as_float_array(points, name="points"), dimension=problem.bounds.dimension)
    objectives = as_float_array(values, name="values").reshape(-1)
    if objectives.size != samples.shape[0]:
        return result
    # Rows 1..H are the history records, and the last row is the final design.
    stored: dict[int, ConstraintValues] = {}
    if reuse_history_residuals:
        for row, item in enumerate(result.history, start=1):
            evaluation = item.evaluation
            if (
                isinstance(item, GradientIteration)
                and evaluation is not None
                and evaluation.constraints is not None
                and np.array_equal(evaluation.point, samples[row])
            ):
                stored[row] = evaluation.constraints
        final = samples.shape[0] - 1
        if final - 1 in stored and np.array_equal(samples[final], samples[final - 1]):
            stored[final] = stored[final - 1]
    # The start has no record, so the batch holds at least one row.
    batch_rows = [row for row in range(samples.shape[0]) if row not in stored]
    batch = problem.evaluate_constraints(samples[batch_rows])
    parts = [(batch_rows, batch)]
    if all(_same_residual_layout(record, batch) for record in stored.values()):
        parts.extend(([row], record) for row, record in stored.items())
    else:
        # Another column layout: the records do not describe these constraints.
        stored_rows = sorted(stored)
        parts.append((stored_rows, problem.evaluate_constraints(samples[stored_rows])))
    inequality = np.empty((samples.shape[0], batch.inequality.shape[1]))
    equality = np.empty((samples.shape[0], batch.equality.shape[1]))
    for rows, part in parts:
        inequality[rows] = part.inequality
        equality[rows] = part.equality
    residuals = ConstraintValues(
        inequality, equality, batch.inequality_tolerance, batch.equality_tolerance
    )
    feasible = residuals.feasible(tolerance) & problem.domain_contains(samples)
    if not np.any(feasible):
        return result
    indices = np.flatnonzero(feasible)
    best = int(indices[np.argmin(objectives[feasible])])
    # The final result is the last candidate row. Keep it only when it is feasible and no
    # feasible candidate improves it.
    if objectives[best] >= result.objective_value and feasible[-1]:
        return result
    selected = replace(
        result,
        point=samples[best].copy(),
        objective_value=float(objectives[best]),
        status=OptimizationStatus.BEST_FEASIBLE_SELECTED,
        solver_status=result.solver_status,
        success=False,
        message=result.message + " Selected the best retained feasible design.",
    )
    if isinstance(selected, GradientOptimizationResult):
        # The final gradient norm belongs to the solver design, not to the selected design.
        return replace(selected, projected_gradient_norm=None)
    if isinstance(
        selected,
        (PatternSearchResult, ConstrainedOptimizationResult, PopulationOptimizationResult),
    ):
        # Replace the residual record of the solver design by that of the selected design.
        return replace(
            selected,
            final_constraints=ConstraintValues(
                residuals.inequality[best : best + 1],
                residuals.equality[best : best + 1],
                residuals.inequality_tolerance,
                residuals.equality_tolerance,
            ),
        )
    return selected


def _same_residual_layout(record: ConstraintValues, batch: ConstraintValues) -> bool:
    """Return whether stored residuals have the columns and tolerances of a fresh batch.

    Parameters
    ----------
    record : ConstraintValues
        Residuals that a solver record stored for one design.
    batch : ConstraintValues
        Residuals of the problem constraints, evaluated now.

    Returns
    -------
    bool
        True when both have the same inequality and equality column counts and equal
        per-column tolerances (or both lack a tolerance).
    """
    if record.inequality.shape[1] != batch.inequality.shape[1]:
        return False
    if record.equality.shape[1] != batch.equality.shape[1]:
        return False
    for stored, fresh in (
        (record.inequality_tolerance, batch.inequality_tolerance),
        (record.equality_tolerance, batch.equality_tolerance),
    ):
        if stored is None or fresh is None:
            if stored is not fresh:
                return False
        elif not np.array_equal(stored, fresh):
            return False
    return True


def _sum_available_counts(left: int | None, right: int | None) -> int | None:
    """Combine sequential work counts while preserving unavailable evidence.

    The function adds two known work counts, or returns None if either count is unavailable.
    Missing evidence must not become a numeric estimate for the combined phases.

    Parameters
    ----------
    left, right : int | None
        Nonnegative work counts of two phases, or None when unavailable.

    Returns
    -------
    int | None
        ``left + right``, or None when either count is None.
    """
    return None if left is None or right is None else left + right
