# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run the workflow policies of :func:`~designoptpy.point.solve` around one selected solver.

The module docstring of :mod:`designoptpy.point.workflow_dispatch` explains each policy, and
:mod:`designoptpy.point.results` defines the accounting boundary. Each workflow here runs the
selected solver unchanged and adds its policies before or after the solver call.

The module also defines two public tools: the violation measure that feasible-start recovery
minimizes (:func:`nonlinear_constraint_violation`), and the bounds of a constraint back-off
(:func:`backed_off_bounds`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, as_float_array
from designoptpy.point._accounting import account_evaluations
from designoptpy.point._linear_witness import linear_violation
from designoptpy.point.adapters import (
    ScipyDifferentialEvolutionOptions,
    ScipyMinimizeOptions,
    scipy_differential_evolution,
    scipy_minimize,
)
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.methods._nonlinear_relaxation import checked_linear_witness
from designoptpy.point.methods._sequential_model import SequentialModelResult
from designoptpy.point.methods.basin_hopping import BasinHoppingResult
from designoptpy.point.methods.dividing_rectangles import DividingRectanglesResult
from designoptpy.point.methods.filter_sqp import FilterSqpResult
from designoptpy.point.methods.gradient_projection import GradientProjectionResult
from designoptpy.point.methods.interior_point import InteriorPointResult
from designoptpy.point.methods.multistart import MultistartResult
from designoptpy.point.methods.nonlinear_branch_and_bound import NonlinearBranchAndBoundResult
from designoptpy.point.methods.outer_approximation import (
    OuterApproximationResult,
    _restore_outer_callbacks,
)
from designoptpy.point.methods.pattern_search import PatternSearchResult
from designoptpy.point.methods.scalarized_pareto_front import (
    ScalarizedParetoFrontResult,
    _restore_scalarized_callbacks,
)
from designoptpy.point.methods.simplicial_homology_global_optimization import (
    SimplicialHomologyResult,
)
from designoptpy.point.methods.simulated_annealing import SimulatedAnnealingResult
from designoptpy.point.methods.spatial_branch_and_bound import (
    SpatialBranchAndBoundResult,
    _restore_spatial_callbacks,
)
from designoptpy.point.methods.stogo import StogoResult
from designoptpy.point.methods.trust_region_sqp import TrustRegionSqpResult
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

    For each design row, the function evaluates the nonlinear constraints once and returns
    ``sum(max(c, 0)) + w * sum(h**2)``. Here ``c`` are the inequality residuals (satisfied when
    ``c <= 0``), ``h`` are the equality residuals (satisfied when ``h = 0``), and
    ``w = equality_residual_weight``. An empty constraint group adds zero.

    Parameters
    ----------
    points : ArrayLike
        Design rows, shape (n_samples, n_variables), or one design vector.
    constraints : NonlinearConstraints
        Constraint source that evaluates the residuals of the rows.
    equality_residual_weight : float
        Finite nonnegative weight ``w`` of the squared equality residuals; default 1.

    Returns
    -------
    ndarray of shape (n_samples,)
        Nonnegative violation of each row. Finite residuals give a finite value unless the sum
        overflows; an overflow gives positive infinity.

    Raises
    ------
    ValueError
        ``equality_residual_weight`` is negative, NaN, or infinite.

    Notes
    -----
    For ``w > 0`` the measure is zero exactly when every constraint holds with zero tolerance. The
    linear inequality term keeps a large violation large, and the squared equality term is smooth at
    ``h = 0``. The weight sets the exchange rate between the two groups, so normalize the residuals
    of each group before you choose it. ``w = 0`` ignores the equalities, also those whose square
    overflows; a zero measure then certifies only the inequalities.
    """

    if not np.isfinite(equality_residual_weight) or equality_residual_weight < 0.0:
        raise ValueError("equality_residual_weight must be finite and nonnegative.")
    return _violation_measure(constraints.evaluate(points), equality_residual_weight)


def _violation_measure(values: ConstraintValues, equality_residual_weight: float) -> FloatArray:
    """Return :func:`nonlinear_constraint_violation` for residuals that are already evaluated.

    Parameters
    ----------
    values : ConstraintValues
        Finite residuals, one row per design.
    equality_residual_weight : float
        Finite nonnegative weight of the squared equality residuals.

    Returns
    -------
    ndarray of shape (n_samples,)
        Nonnegative violation of each row; positive infinity after an overflow.

    Notes
    -----
    A zero weight skips the squares, so an equality whose square overflows cannot give
    ``0 * inf = NaN``.
    """
    inequality = np.sum(np.maximum(values.inequality, 0.0), axis=1)
    if equality_residual_weight == 0.0:
        return np.asarray(inequality, dtype=np.float64)
    equality = equality_residual_weight * np.sum(values.equality**2, axis=1)
    return np.asarray(inequality + equality, dtype=np.float64)


@dataclass(frozen=True, slots=True, eq=False)
class _RecoveryViolation:
    """Recovery objective: the nonlinear constraint violation of a problem.

    The value of each row is :func:`nonlinear_constraint_violation` of ``problem``, and zero for a
    problem without nonlinear constraints. The linear constraints are not part of it: the recovery
    problem keeps them as hard constraints (phase one). A module-level callable record, unlike a
    local function, lets a recovery result with module-level callbacks be saved with ``pickle``.

    Attributes
    ----------
    problem : OptimizationProblem
        Problem whose nonlinear constraints define the violation. During a workflow run, its
        callbacks are the counted, and possibly logged, callbacks of the run.
    equality_residual_weight : float
        Finite positive weight of the squared equality residuals; default 1. Recovery passes
        ``FeasibleStartOptions.equality_residual_weight``.
    """

    problem: OptimizationProblem
    equality_residual_weight: float = 1.0

    def __call__(self, points: FloatArray) -> FloatArray:
        """Return the nonlinear constraint violation of each design row, shape (n_samples,)."""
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
      ``s = min(d, 1/2) * (ub - lb)``. A narrow coordinate thus keeps a feasible interval.
    - One finite bound: ``lb + d <= x`` or ``x <= ub - d``, the absolute back-off ``s = d``.
    - A fixed coordinate (``lb = ub``) and a coordinate without a finite bound stay unchanged.

    For ``d >= 1/2``, or when rounding makes the moved bounds cross, both bounds become the midpoint
    ``lb / 2 + ub / 2``. The smallest back-off is ``min(d, every two-sided s)``, so it is ``d``
    without a two-sided coordinate. The module docstring of
    :mod:`designoptpy.point.workflow_dispatch` explains how ``solve(constraint_backoff=d)`` uses
    these bounds.

    Parameters
    ----------
    lower, upper : ArrayLike
        Lower and upper bounds, one per design variable, with the rules of ``Bounds``: real, not
        NaN, ``lower <= upper``, and infinite only outward (``-inf`` lower, ``+inf`` upper).
    backoff : float
        Finite nonnegative back-off ``d``: a length in design-variable units for one-sided bounds,
        and a fraction of the width for two-sided bounds.

    Returns
    -------
    tightened_lower, tightened_upper : FloatArray
        New arrays of the moved bounds, shape (n_variables,), with
        ``tightened_lower <= tightened_upper``. A zero back-off returns copies of the bounds.
    smallest_backoff : float
        Smallest back-off ``s_min``, finite and nonnegative; 0.0 for a zero back-off.

    Raises
    ------
    ValueError
        ``backoff`` is negative, NaN, or infinite; the bounds have different shapes; or the bounds
        violate the rules of ``Bounds``.

    Notes
    -----
    The code computes ``s = share * ub - share * lb`` with ``share = min(d, 1/2)``. This form cannot
    overflow for finite bounds, but the width ``ub - lb`` can.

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

    A module-level callable record, unlike a local function, keeps a result picklable.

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
        """Return ``c(points) + d``, shape (n_samples, n_inequalities)."""
        count = as_points(points).shape[0]
        residuals = _normalize_constraint_output(
            self.callback(points), sample_count=count, name="inequality"
        )
        return residuals + self.backoff


@dataclass(frozen=True, slots=True, eq=False)
class _ShiftedCombined:
    """Combined constraint callback whose inequality group moves inward by a back-off.

    The equality group stays unchanged. A module-level callable record keeps a result picklable.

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
        """Return ``(c(points) + d, h(points))``; the equality output stays unchanged."""
        count = as_points(points).shape[0]
        inequality, equality = self.callback(points)
        residuals = _normalize_constraint_output(inequality, sample_count=count, name="inequality")
        return residuals + self.backoff, equality


@dataclass(frozen=True, slots=True)
class _BackedOffConstraints(NonlinearConstraints):
    """Nonlinear constraint source of a tightened problem, with the record of its back-offs.

    The inequality callbacks are :class:`_ShiftedInequality` or :class:`_ShiftedCombined` wrappers,
    the equalities are unchanged, and ``tolerance`` is the back-off tolerance. A tightened source
    can be tightened again, for example by a custom solver that calls ``solve`` with its own
    back-off inside a tightened phase. The record of every tightening lets
    :func:`_with_caller_callbacks` rebuild the same source over the caller's callbacks.

    Attributes
    ----------
    backoffs : tuple[tuple[float, float], ...]
        One ``(d, tolerance)`` pair per tightening, oldest first: the finite positive back-off of
        the inequalities and the acceptance tolerance of that tightened source. Two pairs
        ``(d1, t1), (d2, t2)`` give the inequalities ``(c(x) + d1) + d2 <= 0`` with tolerance
        ``t2``. Copies made with ``dataclasses.replace`` keep the record.
    """

    backoffs: tuple[tuple[float, float], ...] = ()


def _backed_off_constraints(
    source: NonlinearConstraints, backoff: float, tolerance: float
) -> _BackedOffConstraints:
    """Return a nonlinear constraint source whose inequalities move inward by a back-off.

    Parameters
    ----------
    source : NonlinearConstraints
        Constraint source with residuals ``c(x) <= 0`` and ``h(x) = 0``.
    backoff : float
        Finite positive back-off ``d``.
    tolerance : float
        Finite nonnegative acceptance tolerance of the tightened source.

    Returns
    -------
    _BackedOffConstraints
        Source with ``c(x) + d <= 0``, the unchanged ``h(x) = 0``, and ``tolerance``. Its wrappers
        call the callbacks of ``source``, so counts and logs record the residuals ``c``. Its
        back-off record is that of ``source`` followed by ``(backoff, tolerance)``.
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

    The tightened problem has the bounds of :func:`backed_off_bounds`, the start rows clipped into
    them, nonlinear inequalities ``c(x) + d <= 0``, linear inequalities ``A x <= b - d``, and
    unchanged equalities. Both constraint sources accept residuals within ``tolerance``.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem to tighten, with continuous variables.
    backoff : float
        Finite positive back-off ``d``.
    tolerance : float | None
        Acceptance tolerance of the tightened sources, or None for ``s_min / 10`` with the smallest
        back-off ``s_min``.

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
    """Return the caller's constraint source in the tightened form that a retained problem used.

    Parameters
    ----------
    retained : NonlinearConstraints | None
        Constraint source of a retained phase or recovery problem, with counted callbacks.
    caller : NonlinearConstraints | None
        Constraint source of the caller's problem.

    Returns
    -------
    NonlinearConstraints | None
        ``caller`` itself, or ``caller`` with the further back-offs and tolerances of ``retained``
        applied in their order.

    Notes
    -----
    The back-off record of ``retained`` starts with the record of the source that its run received.
    Inside a tightened phase, that source is itself tightened, so ``caller`` can hold a record too.
    Only the pairs after that common start tighten ``caller``. A record that does not start with
    the record of ``caller`` describes a source that its run did not derive from ``caller``; the
    function then applies the whole record.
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

    The retained sub-results are the ``search_result`` and ``refinement_result`` phases and each
    recovery ``feasibility_result``, local runs and scalarized subproblems.
    They hold problems with counted callbacks. The module docstring
    of :mod:`designoptpy.point.workflow_dispatch` explains why they get the caller's callbacks. A
    phase result keeps its own start, bounds, linear constraints, and metadata, and gets the
    caller's objective and nonlinear constraints. A recovery result gets the violation of the
    caller's constraints as its objective. A tightened phase, and its recovery result, keep the
    tightened form (:func:`_caller_constraints`). Designs, values, statuses, histories, logs, and
    counts do not change.

    The rebuild is recursive, because a custom ``SolverSpec`` solver can return a workflow result
    with its own phases. It assumes the contract of ``SequentialOptimizationResult``: each phase
    solves the problem of its parent from another start, possibly tightened by a back-off.

    Parameters
    ----------
    result : OptimizationResult | MultiobjectiveOptimizationResult
        Workflow result that the accounting boundary returned. Its ``problem`` is the caller's.
    problem : OptimizationProblem
        Problem that the caller passed to ``solve``.

    Returns
    -------
    OptimizationResult | MultiobjectiveOptimizationResult
        ``result`` itself when it retains no sub-result, otherwise a copy whose retained
        sub-results call only the caller's callbacks.
    """

    def recovery(retained: OptimizationResult) -> OptimizationResult:
        """Return a recovery result that measures the violation of the caller's constraints.

        The copy keeps the equality weight of the recovery options, so ``merit_function`` and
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
        """Return a phase result with the caller's callbacks, also in its sub-results."""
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
    if isinstance(result, ScalarizedParetoFrontResult):
        return _restore_scalarized_callbacks(result, problem)
    if isinstance(
        result,
        (
            SimulatedAnnealingResult,
            BasinHoppingResult,
            MultistartResult,
            SimplicialHomologyResult,
            StogoResult,
            NonlinearBranchAndBoundResult,
            SpatialBranchAndBoundResult,
        ),
    ):
        result = replace(
            result,
            local_runs=tuple(replace(run, result=phase(run.result)) for run in result.local_runs),
        )
    if isinstance(result, OuterApproximationResult):
        return _restore_outer_callbacks(result, problem)
    if isinstance(result, SpatialBranchAndBoundResult):
        source = replace(
            problem,
            constraints=_caller_constraints(result.problem.constraints, problem.constraints),
        )
        return _restore_spatial_callbacks(result, source)
    if isinstance(result, SequentialOptimizationResult):
        result = replace(
            result,
            search_result=phase(result.search_result),
            refinement_result=phase(result.refinement_result),
        )
    return result


def _has_global_bound(result: OptimizationResult) -> bool:
    """Check all phases before restoring the wider domain of a custom workflow."""
    if isinstance(result, SequentialOptimizationResult):
        return _has_global_bound(result.search_result) or _has_global_bound(
            result.refinement_result
        )
    if isinstance(result, SpatialBranchAndBoundResult):
        return result.bound_rigorous
    return isinstance(result, DividingRectanglesResult) and result.lower_bound is not None


def _check_schedule_limit(
    problem: OptimizationProblem, result: OptimizationResult, prior_rows: int
) -> OptimizationResult:
    """Resolve a row tie at schedule completion, before selection and final checks."""
    budget = problem.evaluation_budget
    if (
        prior_rows
        and budget is not None
        and result.status == OptimizationStatus.EVALUATIONS_COMPLETED
        and isinstance(result, (SimulatedAnnealingResult, PopulationOptimizationResult))
        and prior_rows + result.counts.objective + result.counts.constraints == budget.total
    ):
        return replace(
            result,
            status=OptimizationStatus.MAX_EVALUATIONS,
            solver_status=OptimizationStatus.MAX_EVALUATIONS,
            message="The final observation used the last shared evaluation row.",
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
    prior_rows: int = 0,
    return_constraint_tolerance: float | None = None,
    constraint_backoff: float = 0.0,
    backoff_tolerance: float | None = None,
) -> OptimizationResult:
    """Run one scalar solver with the requested logging, recovery, selection, and back-off policies.

    Without recovery, selection, a returned-design tolerance, or a back-off, the function only adds
    the requested loggers and calls the solver, which counts its own work at the logged callbacks.
    Each logged callback runs its user callback once per call, so the run reports the same design
    and counts as a plain solver call. Any of those policies selects the policy path,
    :func:`_run_scalar_policies`, which counts recovery, the solver, selection, and the final check
    as one solver call.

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
        True (default) lets the selection reuse the constraint residuals of gradient-method history
        records; False evaluates every candidate again.
    recovery_generator : np.random.Generator | None
        Shared random generator for integer recovery, or None.
    prior_rows : int
        Rows spent by the preceding search before this phase. Zero for the first phase.
    evaluation_policy : EvaluationOptions
        Merit policy of the solver options: their ``evaluation`` field, or the default policy. A
        result that records no policy, such as that of a custom solver, receives it, as the final
        check of a direct solver call records it.
    return_constraint_tolerance : float | None
        Residual tolerance of the returned-design decisions, or None (default) for the source
        tolerances.
    constraint_backoff : float
        Finite nonnegative back-off; default 0.0 (no tightening).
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
        result = _check_schedule_limit(problem, run(logged), prior_rows)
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
        prior_rows=prior_rows,
        return_constraint_tolerance=return_constraint_tolerance,
        constraint_backoff=constraint_backoff,
        backoff_tolerance=backoff_tolerance,
    )


def _recorded_policy(
    result: OptimizationResult, evaluation_policy: EvaluationOptions
) -> EvaluationOptions:
    """Return the merit policy that ``result`` records, else ``evaluation_policy``."""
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
    prior_rows: int = 0,
    return_constraint_tolerance: float | None = None,
    constraint_backoff: float = 0.0,
    backoff_tolerance: float | None = None,
) -> OptimizationResult:
    """Recover a feasible start, run the solver, and select the best retained feasible design.

    The accounting boundary counts every callback row of these steps and makes the final check of
    the returned design. It reads the keyword ``return_constraint_tolerance`` for that check. The
    loggers wrap the counted callbacks inside this call, so the logs record the recovery and solver
    calls but not the selection and final-check calls.

    With a positive ``constraint_backoff``, recovery, the solver, and the selection run on the
    tightened problem (:func:`_backed_off_problem`). The shift wraps the counted and logged
    callbacks, so counts and logs record the original residuals ``c``. The decorator also reads
    ``constraint_backoff``: the records of the result describe the tightened problem, so the
    decorator ignores them and judges the returned design with one counted query of the original
    constraints.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with counted callbacks, supplied by the accounting boundary.
    return_constraint_tolerance : float | None
        Residual tolerance of the selection candidates and of the final check, or None (default) for
        the source tolerances. Recovery keeps the source tolerances. With a back-off, the selection
        judges the tightened problem with its own tolerance instead.
    run, log_evaluations, log_history_limit, feasible_start, return_best_feasible
        As for :func:`_run_scalar_workflow`.
    reuse_history_residuals, recovery_generator, evaluation_policy, prior_rows
        As for :func:`_run_scalar_workflow`.
    constraint_backoff, backoff_tolerance
        As for :func:`_run_scalar_workflow`.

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
        if problem.constraints is not None:
            # The initial check and each recovery objective call evaluate every
            # nonlinear source. Linear constraints require no callback rows.
            checked = len(problem.initial_design)
            if feasibility is not None:
                checked += feasibility.counts.objective
            prior_rows += checked * problem.constraints.callback_count
    solved = _check_schedule_limit(problem, run(prepared), prior_rows)
    # A custom specification can supply exact derivatives and interval bounds
    # inside its callable. Only the result reveals that it certified a subset.
    if constraint_backoff > 0.0 and _has_global_bound(solved):
        raise ValueError("constraint_backoff would restrict the domain of the global gap test.")
    result = replace(
        solved,
        problem=problem,
        objective_log=None if objective_logger is None else objective_logger.history,
        constraint_log=None if constraint_logger is None else constraint_logger.history,
        feasibility_result=feasibility,
        feasibility_options=None if feasibility is None else feasibility.feasibility_options,
        evaluation_options=_recorded_policy(solved, evaluation_policy),
    )
    if (
        isinstance(
            result,
            (NonlinearBranchAndBoundResult, OuterApproximationResult, SpatialBranchAndBoundResult),
        )
        and return_constraint_tolerance is not None
        and problem.linear_constraints is not None
        and result.final_constraints is not None
        and constraint_backoff == 0.0
    ):
        # A linear residual that passed the source tolerance can fail the return tolerance.
        result = replace(
            result,
            final_constraints=checked_linear_witness(
                problem.linear_constraints,
                result.point,
                result.final_constraints,
                return_constraint_tolerance,
            ),
        )
    if (
        isinstance(
            result,
            (
                DividingRectanglesResult,
                NonlinearBranchAndBoundResult,
                OuterApproximationResult,
                SpatialBranchAndBoundResult,
            ),
        )
        and return_constraint_tolerance is not None
        and result.final_constraints is not None
        and not result.final_constraints.feasible(return_constraint_tolerance)[0]
    ):
        # The lower bound still holds on a subset. Its upper bound needs a feasible design.
        if isinstance(result, DividingRectanglesResult):
            result = replace(result, gap=None)
        elif isinstance(result, SpatialBranchAndBoundResult):
            result = replace(result, absolute_gap=None, relative_gap=None)
        else:
            result = replace(result, absolute_gap=None, relative_gap=None, heuristic_gap=None)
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

    Both phases run :func:`_run_scalar_workflow` with the same policies, and the refinement starts
    from the design of the search. The top-level design, objective, status, ``solver_status``,
    ``success``, message, and ``evaluation_options`` come from the phase that
    :func:`_refinement_is_returned` selects from the verdicts of :func:`_phase_feasible`. The
    accounting boundary fills the callback row and batch counts, because it observes every row of
    both phases. The combined history offsets the refinement history identifiers by the completed
    search iterations; each phase result keeps its own identifiers.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with counted callbacks, supplied by the accounting boundary.
    search_run, refinement_run : Callable[[OptimizationProblem], OptimizationResult]
        Search and refinement solvers with their options bound.
    search_generator, refinement_generator : np.random.Generator | None
        Shared random generators of the two phases, used for integer recovery, or None.
    search_policy, refinement_policy : EvaluationOptions
        Merit policies of the phase options, with the rule of ``evaluation_policy`` of
        :func:`_run_scalar_workflow`. The selection compares the phases on these policies.
    return_constraint_tolerance : float | None
        Residual tolerance of both phase verdicts, of the selection candidates of both phases, and
        of the final check of the returned design, or None (default) for the source tolerances.
    refinement_backoff : float
        Constraint back-off of the refinement phase only; default 0.0 (no tightening). The
        refinement phase then solves the tightened problem, and its own accounting boundary judges
        its design with one counted query of the original constraints. That verdict enters the
        phase selection. The decorator of this function reads this keyword: under a finite budget, a
        returned refinement design keeps the verdict of that query. The keyword is not named
        ``constraint_backoff``, because the combined result holds no record of the tightened
        problem; the decorator keeps its ordinary rules for every other case.
    backoff_tolerance : float | None
        Tolerance of the tightened refinement problem, or None (default) for ``s_min / 10``.
    log_evaluations, log_history_limit, feasible_start, return_best_feasible
        As for :func:`_run_scalar_workflow`; each policy applies to both phases.
    reuse_history_residuals
        As for :func:`_run_scalar_workflow`.

    Returns
    -------
    SequentialOptimizationResult
        Combined result with both phase results and ``returned_phase``. Iterations, subproblem
        counts, histories, and logs cover both phases. Gradient and Hessian counts are the sums of
        the phases, or None when either phase reports them as unavailable.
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
        prior_rows=search.counts.objective + search.counts.constraints,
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
        # The accounting boundary replaces the row and batch counts with the rows it observed.
        counts=EvaluationCounts(
            gradient=_sum_available_counts(search.counts.gradient, refinement.counts.gradient),
            hessian=_sum_available_counts(search.counts.hessian, refinement.counts.hessian),
            hessian_vector_products=(
                search.counts.hessian_vector_products + refinement.counts.hessian_vector_products
            ),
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
    """Return the final-check verdict of one phase; check the design when the solver did not.

    A bundled solver sets ``feasible`` itself; with a returned-design tolerance, the phase ran on
    the policy path, whose boundary used that tolerance. A custom solver can leave ``feasible``
    None. The function then checks the phase design: it must lie in the domain, and every residual
    must meet its tolerance. Each nonlinear constraint callback evaluates the design once, and the
    workflow counts these rows; linear rows cost no callback row.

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
        ``result.feasible`` when the solver set it. Otherwise the verdict of the check, or None when
        no design was evaluated (a NaN objective) or the budget denied the check.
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
        passed = bool(problem.evaluate_constraints(result.point).feasible(tolerance)[0])
    except EvaluationBudgetExceededError:
        return None
    linear = problem.linear_constraints
    if linear is None or not passed:
        return passed
    return linear_violation(linear, result.point) <= (
        linear.tolerance if tolerance is None else tolerance
    )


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

    The refinement design is returned only when its verdict is True and one of these conditions
    holds:

    - The search verdict is False or None.
    - Both phases use the same effective merit policy, and the refinement objective is at most the
      search objective. Equal costs keep the refinement, the later phase.
    - The phases use different merit policies. Their objective values then have different scales,
      so no cost comparison is possible.

    Otherwise, including when neither phase passed, the search design is returned.

    Parameters
    ----------
    search, refinement : OptimizationResult
        Results of the search and refinement phases.
    search_feasible, refinement_feasible : bool | None
        Verdicts of the phases from :func:`_phase_feasible`; None is unavailable.
    search_policy, refinement_policy : EvaluationOptions
        Effective merit policies of the phases (:func:`_recorded_policy`).

    Returns
    -------
    bool
        True when the workflow returns the refinement design.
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

    Recovery runs only when an initial row is infeasible. An initial matrix of shape
    ``(0, n_variables)`` requests a generated population and skips recovery. The workflow keeps the
    complete nondominated archive, because several objectives define no single optimum. The
    accounting boundary makes no final check of an archive, so logging changes no count.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with counted callbacks, supplied by the accounting boundary.
    run : Callable[[OptimizationProblem], MultiobjectiveOptimizationResult]
        Pareto solver with its options bound.
    log_evaluations, log_history_limit, feasible_start, recovery_generator
        As for :func:`_run_scalar_workflow`.

    Returns
    -------
    MultiobjectiveOptimizationResult
        Pareto result with the start used (``initial_feasible_design``), the logs, the recovery
        result, and the recovery objective value in ``constraint_violation_feasible`` (None without
        recovery). The recovery result does not certify the original constraints.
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
    """Return a copy of a problem with another initial design, checked against the bounds."""

    return replace(problem, initial_design=as_float_array(initial, name="initial_design"))


def _logged_problem(
    problem: OptimizationProblem, *, enabled: bool, history_limit: int | None = None
) -> tuple[OptimizationProblem, ObjectiveLogger | None, ConstraintLogger | None]:
    """Return a copy of a problem whose callbacks are logged, with its own loggers.

    The logged constraints keep the callback layout of the problem (see
    :class:`~designoptpy.point.ConstraintLogger`) and its nonlinear source tolerance. Linear
    constraints stay coefficient arithmetic. The logged view of a tightened source keeps its
    back-off record, so a source tightened over the view records every tightening of the problem.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose callbacks to log.
    enabled : bool
        False returns ``problem`` unchanged and no loggers.
    history_limit : int | None
        Nonnegative cap on the retained calls of each logger; None retains every call.

    Returns
    -------
    tuple[OptimizationProblem, ObjectiveLogger | None, ConstraintLogger | None]
        The logged problem, its objective logger, and its constraint logger. The loggers are None
        when logging is off; the constraint logger is also None without nonlinear constraints.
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
    """Return a problem with a feasible start, or with the start that phase-one recovery finds.

    The function keeps an accepted initial row under the requested policy. Otherwise it starts
    recovery from the initial row with the smallest summed violation of every constraint source,
    linear rows included (:meth:`ConstraintValues.total_violation`). Recovery then minimizes
    :class:`_RecoveryViolation` with the linear constraints and integer variables as hard
    requirements: SciPy SLSQP for a continuous problem, SciPy differential evolution for an integer
    problem. The ranking and the recovery objective therefore use different measures.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose initial designs are checked.
    all_initial_points_must_be_feasible : bool
        True (Pareto policy) keeps the initial rows only when all of them are feasible. False
        (scalar policy, default) starts from the first feasible row when one exists.
    options : FeasibleStartOptions
        Recovery work limits, random generator, and optional row limit.
    generator : np.random.Generator | None
        Workflow generator, used when ``options.rng`` is None.

    Returns
    -------
    problem : OptimizationProblem
        ``problem`` unchanged, or a copy that starts from the first feasible row or from the
        recovered design. The caller continues from it also when recovery found no feasible design.
    feasibility_result : OptimizationResult | None
        Result of the recovery solve, or None when no recovery ran. Its objective value is the
        nonlinear violation at the recovered design, without tolerance. It checks only the bounds
        and the linear constraints; the original residuals with their source tolerances decide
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
    """Select the best feasible design among the start, the retained history, and the final design.

    A candidate is feasible when its residuals meet their tolerances (the source tolerances, or
    ``tolerance``) and it lies in the problem domain: inside the bounds, with integer values for the
    integer variables. A final design that violates either rule, for example a sampling point
    outside the bounds, is infeasible. Only finite objectives compete for selection. A qualifying
    candidate can replace an infeasible design or one with unavailable merit. Evaluation logs add no
    candidate and no callback call. The retained history limits the earlier candidates.

    The function evaluates the candidate constraints in one batch. With ``reuse_history_residuals``,
    a ``GradientIteration`` record whose evaluation point equals its point gives its stored
    residuals instead, and so does the final design when it equals the last record point. Only the
    other candidates, at least the start, enter the batch. Stored residuals count only when their
    columns and tolerances equal those of the batch (:func:`_same_residual_layout`); otherwise their
    rows are evaluated too.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose constraints, bounds, and integer variables define feasibility.
    result : OptimizationResult
        Solver result whose start, retained history, and final design are the candidates.
    reuse_history_residuals : bool
        True (default) reuses stored residuals at the same design. False evaluates every candidate
        again, for a constraint model that can change between calls.
    tolerance : float | None
        Residual tolerance of every candidate, or None (default) for the source tolerances.

    Returns
    -------
    OptimizationResult
        ``result`` unchanged, or a copy with the selected design, its objective value, status
        BEST_FEASIBLE_SELECTED, and ``success`` False; ``solver_status`` keeps the termination of
        the solver run. A selected :class:`GradientOptimizationResult` has
        ``projected_gradient_norm=None``, because that norm belongs to the solver design. A
        trust-region copy keeps ``final_radius``, which describes the run. A pattern-search,
        constrained, or population copy gets the residuals of the selected design in
        ``final_constraints``. The copy drops stationarity and multiplier checks that apply
        only to the solver design.
    """

    points = [result.initial_point, *(item.point for item in result.history), result.point]
    values = [
        result.initial_objective_value,
        *(item.objective_value for item in result.history),
        result.objective_value,
    ]
    samples = as_points(as_float_array(points, name="points"), dimension=problem.bounds.dimension)
    objectives = as_float_array(values, name="values").reshape(-1)
    if objectives.size != samples.shape[0] or not np.any(np.isfinite(objectives)):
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
    feasible = (
        np.isfinite(objectives) & residuals.feasible(tolerance) & problem.domain_contains(samples)
    )
    linear = problem.linear_constraints
    if linear is not None:
        limit = linear.tolerance if tolerance is None else tolerance
        for candidate in np.flatnonzero(feasible):
            feasible[candidate] = linear_violation(linear, samples[candidate]) <= limit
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
    if isinstance(selected, BasinHoppingResult):
        selected = replace(selected, best_run_index=None)
    if isinstance(selected, (NonlinearBranchAndBoundResult, OuterApproximationResult)):
        selected = replace(
            selected, lower_bound=None, absolute_gap=None, relative_gap=None, heuristic_gap=None
        )
    if isinstance(selected, SpatialBranchAndBoundResult):
        selected = replace(
            selected, lower_bound=None, absolute_gap=None, relative_gap=None, bound_rigorous=False
        )
    if isinstance(selected, DividingRectanglesResult):
        selected = replace(selected, lower_bound=None, gap=None)
    if isinstance(
        selected,
        (GradientProjectionResult, InteriorPointResult, FilterSqpResult, TrustRegionSqpResult),
    ):
        selected = replace(selected, kkt=None)
    if isinstance(selected, ConstrainedOptimizationResult):
        selected = replace(selected, stationarity_evidence=None)
    if isinstance(
        selected,
        (
            PatternSearchResult,
            ConstrainedOptimizationResult,
            PopulationOptimizationResult,
            DividingRectanglesResult,
            BasinHoppingResult,
            MultistartResult,
            SimplicialHomologyResult,
            SequentialModelResult,
        ),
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
    """Return whether stored residuals have the columns and tolerances of a new batch.

    Parameters
    ----------
    record : ConstraintValues
        Residuals that a solver record stored for one design.
    batch : ConstraintValues
        Residuals of the problem constraints, evaluated now.

    Returns
    -------
    bool
        True when both have the same inequality and equality column counts and equal per-column
        tolerances, or both lack a tolerance.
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
    """Return ``left + right``, or None when either count is unavailable.

    A missing count must not become a numeric estimate for the combined phases.
    """
    return None if left is None or right is None else left + right
