# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Outer approximation for convex mixed-integer nonlinear programs.

Fixing the integers gives a continuous nonlinear program (NLP). A feasible
design supplies an upper bound. If the solve leaves a violated constraint,
a feasibility NLP minimizes the sum of squared excesses with the same
integers fixed. A positive final violation cannot exclude that assignment.

For a differentiable convex function f, its tangent at a underestimates f:

    f(a) + grad f(a) @ (x - a) <= f(x).

The mixed-integer linear master minimizes an extra variable t. It requires
each objective tangent to lie below t. Each convex inequality tangent
must meet the original row tolerance. An affine equality contributes both
signs. The master keeps the original bounds and integer restrictions.
These cuts include every feasible x with t = f(x). Thus a checked master
lower bound also bounds the nonlinear minimum. The master proposes the
next design. Cutting at both that design and the next NLP endpoint can
tighten the model even when the integers repeat.

The certificate assumes deterministic, accurate values and derivatives on
the continuous box. Cut offsets round outward from exact arithmetic on the
supplied binary numbers. Numerical derivatives or nonconvex functions can
give invalid underestimators. The master then guides a heuristic search
only. A weak model can be unbounded even for a bounded nonlinear minimum.
See Duran and Grossmann (1986) and Fletcher and Leyffer (1994).

Examples
--------
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0] - 1.25)**2, [0], [0], [3], integer_variables=[0])
>>> result = outer_approximation(
...     problem, options=OuterApproximationOptions(assume_convex=True),
...     gradient_function=lambda scalar, x: 2 * (x - 1.25))
>>> result.point.tolist(), result.status.value
([1.0], 'optimal')
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from time import perf_counter

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.differentiation import DerivativePolicy
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods._barrier import linearize
from designoptpy.point.methods._gap import _round_up, checked_gaps
from designoptpy.point.methods._gradient import GradientFunction
from designoptpy.point.methods._local_run import LocalRunRecord
from designoptpy.point.methods._nonlinear_relaxation import (
    LinearWitnessError,
    _SearchOptions,
    checked_linear_witness,
    linear_feasible,
    linear_jacobians,
    solve_relaxation,
)
from designoptpy.point.methods.branch_and_bound import (
    BranchAndBoundOptions,
    BranchAndBoundResult,
    branch_and_bound,
)
from designoptpy.point.methods.constrained import (
    JacobianFunction,
    StationarityOptions,
    _constrained_result,
)
from designoptpy.point.methods.sequential_quadratic_programming import SqpOptions
from designoptpy.point.problem import (
    Bounds,
    ConstraintValues,
    LinearConstraints,
    OptimizationProblem,
)
from designoptpy.point.program_models import LinearProgram
from designoptpy.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    ConstraintLinearization,
    EvaluationBudgetExceededError,
    EvaluationCounts,
    OptimizationStatus,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class OuterApproximationOptions(_SearchOptions):
    """Controls for :func:`outer_approximation`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    assume_convex : bool, default=False
        Assert convexity of the scalar objective and inequalities, and affine equalities.
        An incorrect assertion can invalidate the lower bound and the result.
    local_solver : {"sqp", "interior-point"}, default="sqp"
        Continuous solver for the fixed assignments and feasibility searches.
    local_options : SqpOptions | InteriorPointOptions | None, default=None
        None uses the solver defaults. The outer options set the evaluation policy
        and row budget. Feasibility searches have no constraint multiplier seeds.
    master_options : BranchAndBoundOptions | None, default=None
        Controls for each master. None uses the branch-and-bound defaults.
    absolute_gap, relative_gap : float, defaults 1e-5 and 1e-6
        Finite nonnegative gap limits. Either limit can close the search.
        Tradeoff: larger limits can save iterations but permit a larger objective error.
    max_iterations : int, default=1000
        Maximum number of master solves, at least zero.
    max_evaluations : int, default=100000
        Maximum combined objective and nonlinear constraint rows, at least zero.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Only the scalarizer can change. All constraints remain explicit.
    history_stride : int, default=1
        Keep the first, latest and every such iteration. At least one.
    history_limit : int | None, default=None
        Maximum retained iterations, at least zero. None imposes no limit.
        Local results remain available. Limit their histories with local_options.
    stop_callback : StopCallback | None, default=None
        Receives each completed iteration. True stops before the gap test.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type, value or combination.
    """

    assume_convex: bool = False
    master_options: BranchAndBoundOptions | None = None

    def __post_init__(self) -> None:
        """Validate all controls before calling the model."""
        if not isinstance(self.assume_convex, bool):
            raise TypeError("assume_convex must be a boolean.")
        if self.master_options is not None and not isinstance(
            self.master_options, BranchAndBoundOptions
        ):
            raise TypeError("master_options must be BranchAndBoundOptions or None.")
        _SearchOptions.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class OuterApproximationIteration(ConstrainedIteration):
    """One master solve and the best feasible design or, before feasibility, the start.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    master : BranchAndBoundResult
        Linear master result. Its last coordinate represents the objective.
        Its status and bounds apply to the master alone.
    feasibility_search : bool
        True if the fixed assignment needed a feasibility search.
    lower_bound : float | None
        Strongest checked nonlinear lower bound so far. None when unavailable.
    """

    master: BranchAndBoundResult
    feasibility_search: bool
    lower_bound: float | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class OuterApproximationResult(ConstrainedOptimizationResult):
    """Best feasible design or the start when no feasible design was found.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    OPTIMAL requires a checked global gap within tolerance. INFEASIBLE requires
    a checked empty master with valid cuts. With unchecked cuts, CONVERGED
    requires an optimal master that proposes the incumbent integers, a small
    estimated gap and a passed stationarity check with those integers fixed.
    This is a local test only. STALLED means the master gave no new design.

    Attributes
    ----------
    local_runs : tuple[LocalRunRecord, ...]
        Fixed assignments and feasibility searches in solve order. Each
        feasibility search minimizes squared violation. If the starting sum
        could overflow, it divides all excesses by the largest starting excess
        before squaring. This common scale stays fixed throughout the search.
        If a probe overflows, the failed run keeps the start and its observed
        merit. Zero iterations then means the iteration count is unavailable.
    objective_value : float
        NaN when the initial objective was unavailable or an exact linear
        violation exceeded the finite range. In the latter case,
        initial_objective_value retains the observed cost.
    feasibility_runs : tuple[int, ...]
        Zero-based indices of feasibility searches in local_runs.
    lower_bound : float | None
        Strongest checked master lower bound from valid cuts. None if unavailable.
    absolute_gap, relative_gap : float | None
        Incumbent objective minus lower bound, and this difference divided
        by the larger of one and the absolute incumbent objective. Each gap
        rounds upward. None means unavailable.
    heuristic_gap : float | None
        Absolute gap estimate for unchecked cuts. None without ordered
        finite estimates. It provides no optimality certificate.
    counts : EvaluationCounts
        Subproblems count continuous solves and linear master solves.
    """

    local_runs: tuple[LocalRunRecord, ...]
    feasibility_runs: tuple[int, ...]
    lower_bound: float | None
    absolute_gap: float | None
    relative_gap: float | None
    heuristic_gap: float | None


class _RecoveryOverflowError(ArithmeticError):
    """A trial has unrepresentable squared violation at the chosen scale."""


@dataclass(frozen=True, slots=True)
class _SquaredViolation:
    """Smooth objective for the feasibility NLP, with all original residuals."""

    problem: OptimizationProblem
    scale: float

    def __call__(self, points: FloatArray) -> FloatArray:
        """Measure the squared distance of each residual from its accepted interval."""
        inequality, equality = self.problem.evaluate_constraints(points)._excesses(None)
        try:
            with np.errstate(over="raise"):
                return np.asarray(
                    np.sum((inequality / self.scale) ** 2, axis=1)
                    + np.sum((equality / self.scale) ** 2, axis=1)
                )
        except FloatingPointError as error:
            raise _RecoveryOverflowError(
                "The scaled squared violation exceeds the float64 range."
            ) from error


def _feasibility_search(
    fixed: OptimizationProblem,
    point: FloatArray,
    scale: float,
    options: OuterApproximationOptions,
) -> tuple[ConstrainedOptimizationResult, bool]:
    """Return the recovery record and whether a probe overflowed before solver exit."""
    objective = _SquaredViolation(fixed, scale)
    violation = replace(
        fixed,
        initial_design=point,
        objective=objective,
        constraints=None,
        linear_constraints=None,
        evaluation_budget=None,
    )
    controls = options.local_options
    if isinstance(controls, SqpOptions):
        controls = replace(
            controls,
            initial_inequality_multipliers=None,
            initial_equality_multipliers=None,
        )

    # A callback exception leaves no local result. Keep the work up to that batch.
    rows = batches = 0
    initial = math.nan

    def measured(points: FloatArray) -> FloatArray:
        nonlocal rows, batches, initial
        rows += len(points)
        batches += 1
        values = objective(points)
        if batches == 1 and len(points) == 1 and np.array_equal(points[0], point):
            initial = float(values[0])
        return values

    started = perf_counter()
    try:
        solved = solve_relaxation(
            replace(violation, objective=measured),
            solver=options.local_solver,
            local_options=controls,
            caller_problem=violation,
        )
    except _RecoveryOverflowError as error:
        failed = ConstrainedOptimizationResult(
            problem=violation,
            initial_point=point,
            initial_objective_value=initial,
            point=point,
            objective_value=initial,
            final_constraints=None,
            status=OptimizationStatus.NUMERICAL_ERROR,
            success=False,
            message=str(error),
            n_iterations=0,
            counts=EvaluationCounts(
                objective=rows,
                objective_batches=batches,
                constraint_batches=0,
                gradient=None,
                hessian=None,
            ),
            evaluation_options=EvaluationOptions(),
            elapsed_seconds=perf_counter() - started,
        )
        return failed, True
    return solved, False


def _restore_outer_callbacks(
    result: OuterApproximationResult, problem: OptimizationProblem
) -> OuterApproximationResult:
    """Restore caller callbacks in both kinds of retained continuous solves."""
    from designoptpy.point.workflow_wrappers import _caller_constraints

    runs: list[LocalRunRecord] = []
    for run in result.local_runs:
        local = run.result.problem
        violation = local.objective
        source = violation.problem if isinstance(violation, _SquaredViolation) else local
        restored = replace(
            source,
            objective=problem.objective,
            constraints=_caller_constraints(source.constraints, problem.constraints),
        )
        if isinstance(violation, _SquaredViolation):
            restored = replace(local, objective=replace(violation, problem=restored))
        runs.append(replace(run, result=replace(run.result, problem=restored)))
    return replace(result, local_runs=tuple(runs))


type _Cuts = dict[tuple[float, ...], float]


class _CutOverflowError(OverflowError):
    """The cut has no finite right-hand side."""


def _add(cuts: _Cuts, row: FloatArray, rhs: Fraction) -> None:
    """Keep the strongest parallel cut, rounding its right-hand side outward."""
    limit = _round_up(rhs)
    if limit is None:
        raise _CutOverflowError("A cut right-hand side exceeds the finite range.")
    key = tuple(row)
    if limit < cuts.get(key, math.inf):
        cuts[key] = limit


def _linear_cuts(cuts: _Cuts, source: LinearConstraints) -> None:
    """Preserve supplied coefficients and tolerances without evaluating a residual."""
    tolerance = Fraction(float(source.tolerance))
    for matrix, rhs, signs in (
        (source.inequality_matrix, source.inequality_rhs, (1,)),
        (source.equality_matrix, source.equality_rhs, (1, -1)),
    ):
        for row, limit in zip(np.asarray(matrix), np.asarray(rhs), strict=True):
            for sign in signs:
                _add(cuts, np.r_[sign * row, 0.0], tolerance + sign * Fraction(float(limit)))


def _tangents(
    cuts: _Cuts,
    problem: OptimizationProblem,
    objective: float,
    values: ConstraintValues,
    derivatives: ConstraintLinearization,
) -> None:
    """Append the objective epigraph and nonlinear constraint tangents."""
    point = derivatives.point

    def offset(slope: FloatArray, value: float) -> Fraction:
        """Compute slope @ point - value without cancellation."""
        total = -Fraction(float(value))
        for j in np.flatnonzero(slope):
            total += Fraction(float(slope[j])) * Fraction(float(point[j]))
        return total

    gradient = derivatives.objective_gradient
    _add(cuts, np.r_[gradient, -1.0], offset(gradient, objective))
    if problem.constraints is None:
        return
    tolerance = Fraction(float(problem.constraints.tolerance))
    linear = problem.linear_constraints
    ni = 0 if linear is None else np.asarray(linear.inequality_rhs).size
    ne = 0 if linear is None else np.asarray(linear.equality_rhs).size
    for slope, residual in zip(
        derivatives.inequality_jacobian[ni:], values.inequality[0, ni:], strict=True
    ):
        _add(cuts, np.r_[slope, 0.0], tolerance + offset(slope, residual))
    for slope, residual in zip(
        derivatives.equality_jacobian[ne:], values.equality[0, ne:], strict=True
    ):
        intercept = offset(slope, residual)
        _add(cuts, np.r_[slope, 0.0], tolerance + intercept)
        _add(cuts, np.r_[-slope, 0.0], tolerance - intercept)


def outer_approximation(
    problem: OptimizationProblem,
    *,
    options: OuterApproximationOptions | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
) -> OuterApproximationResult:
    """Alternate fixed-integer nonlinear solves with a linear master.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One start and at least one integer variable with bounds in [-2**53, 2**53].
        The model must accept fractional inputs for numerical differentiation.
    options : OuterApproximationOptions | None
        None selects the defaults.
    gradient_function : GradientFunction | None
        Exact gradient (scalar, point) of the scalar objective in all coordinates.
    jacobian_function : JacobianFunction | None
        Exact (problem, point) callback returning inequality and equality
        Jacobians with one row per residual, linear rows first.

    Returns
    -------
    OuterApproximationResult
        A certificate requires assume_convex=True and exact first derivatives.
        Missing derivatives use finite differences, except for known linear rows.

    Raises
    ------
    TypeError, ValueError
        The problem, options or callback outputs violate these requirements.
    """
    controls = OuterApproximationOptions() if options is None else options
    if not isinstance(controls, OuterApproximationOptions):
        raise TypeError("options must be OuterApproximationOptions.")
    if not problem.has_integer_variables:
        raise ValueError("outer_approximation requires integer_variables.")
    if len(problem.initial_design) != 1:
        raise ValueError("outer_approximation requires exactly one initial design.")
    integers = np.asarray(problem.integer_variables)
    if np.any(problem.bounds.lower[integers] < -(2**53)) or np.any(
        problem.bounds.upper[integers] > 2**53
    ):
        raise ValueError("Integer bounds must be finite and within [-2**53, 2**53].")
    result = _search(
        with_row_cap(problem, controls.max_evaluations),
        options=controls,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
    )
    return _restore_outer_callbacks(replace(result, problem=problem), problem)


@account_evaluations
def _search(
    problem: OptimizationProblem,
    *,
    options: OuterApproximationOptions,
    gradient_function: GradientFunction | None,
    jacobian_function: JacobianFunction | None,
) -> OuterApproximationResult:
    integers = np.asarray(problem.integer_variables)
    continuous = replace(problem, integer_variables=None)
    evaluator = ObjectiveEvaluator(
        replace(continuous, constraints=None, linear_constraints=None), options.evaluation
    )
    if jacobian_function is None and problem.constraints is None:
        jacobian_function = linear_jacobians
    certified = (
        options.assume_convex and gradient_function is not None and jacobian_function is not None
    )
    start = problem.initial_design[0]
    best = proposal = start
    initial_value = value = math.nan
    upper = math.inf
    lower: float | None = None
    estimate: float | None = None
    witness: ConstraintValues | None = None
    cuts: _Cuts = {}
    visited: set[tuple[float, ...]] = set()
    history: list[ConstrainedIteration] = []
    runs: list[LocalRunRecord] = []
    feasibility_runs: list[int] = []
    completed = 0
    evidence = None
    status = OptimizationStatus.MAX_ITERATIONS
    message = "The search reached the master solve limit."

    def accept(point: FloatArray, cost: float, residuals: ConstraintValues) -> bool:
        """Check original feasibility before changing the incumbent."""
        nonlocal best, value, witness, upper
        feasible = (
            bool(problem.domain_contains(point)[0])
            and bool(residuals.feasible()[0])
            and linear_feasible(problem.linear_constraints, point)
        )
        if feasible and math.isfinite(cost) and cost < upper:
            best, value, witness, upper = point, cost, residuals, cost
        return feasible

    def retain(local: ConstrainedOptimizationResult) -> None:
        """Keep local evidence even when a budget stops the run."""
        runs.append(LocalRunRecord(local.problem.initial_design[0], local, local.counts))
        evaluator.gradient_evaluations += local.counts.gradient or 0
        evaluator.hessian_evaluations += local.counts.hessian or 0
        evaluator.subproblem_evaluations += 1

    try:
        initial_value = value = evaluator.scalar(start)
        witness = checked_linear_witness(
            problem.linear_constraints, start, problem.evaluate_constraints(start)
        )
        accept(start, value, witness)
        if problem.linear_constraints is not None:
            _linear_cuts(cuts, problem.linear_constraints)
        while completed < options.max_iterations:
            # First minimize the original objective with the proposed integers fixed.
            visited.add(tuple(proposal))
            lo, hi = problem.bounds.lower.copy(), problem.bounds.upper.copy()
            lo[integers] = hi[integers] = proposal[integers]
            fixed = replace(continuous, bounds=Bounds(lo, hi), initial_design=proposal)
            local = solve_relaxation(
                fixed,
                solver=options.local_solver,
                local_options=options.local_options,
                evaluation=options.evaluation,
                gradient_function=gradient_function,
                jacobian_function=jacobian_function,
            )
            retain(local)
            point, cost, residuals = local.point, local.objective_value, local.final_constraints
            feasible = residuals is not None and accept(point, cost, residuals)
            if local.status is OptimizationStatus.MAX_EVALUATIONS:
                status = local.status
                message = "The evaluation budget interrupted a fixed assignment."
                break

            # A local failure is no proof. Seek a useful constraint tangent instead.
            if not feasible:
                scale = 1.0
                if residuals is not None:
                    count = residuals.inequality.size + residuals.equality.size
                    largest = float(residuals.violation(None)[0])
                    if count and largest >= math.sqrt(np.finfo(float).max / count):
                        scale = largest
                recovery, overflow = _feasibility_search(fixed, point, scale, options)
                feasibility_runs.append(len(runs))
                retain(recovery)
                if overflow:
                    status, message = recovery.status, recovery.message
                    break
                if recovery.status is OptimizationStatus.MAX_EVALUATIONS:
                    status = recovery.status
                    message = "The evaluation budget interrupted a feasibility search."
                    break
                point = recovery.point
                cost = evaluator.scalar(point)
                residuals = problem.evaluate_constraints(point)
                accept(point, cost, residuals)
            if residuals is None or not math.isfinite(cost):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The fixed assignment supplied no finite tangent."
                break

            # Differentiate on the full box. Fixed integer bounds would give zero
            # numerical slopes precisely where the master needs to compare assignments.
            anchors = [(point, cost, residuals)]
            if not np.array_equal(point, proposal):
                trial = local.initial_objective_value
                rows = problem.evaluate_constraints(proposal)
                accept(proposal, trial, rows)
                anchors.append((proposal, trial, rows))
            for anchor, objective, rows in anchors:
                if not math.isfinite(objective):
                    continue
                derivatives = linearize(
                    continuous,
                    evaluator,
                    anchor,
                    objective,
                    rows,
                    DerivativePolicy(),
                    gradient_function,
                    jacobian_function,
                )
                _tangents(cuts, problem, objective, rows, derivatives)

            master = branch_and_bound(
                LinearProgram(
                    linear=np.r_[np.zeros(start.size), 1.0],
                    constant=0.0,
                    bounds=Bounds(
                        np.r_[problem.bounds.lower, -np.inf], np.r_[problem.bounds.upper, np.inf]
                    ),
                    inequality_matrix=np.asarray(list(cuts)),
                    inequality_rhs=np.asarray(list(cuts.values())),
                    integer_variables=integers,
                ),
                options=options.master_options,
            )
            evaluator.subproblem_evaluations += 1
            if master.lower_bound is not None:
                estimate = (
                    master.lower_bound if estimate is None else max(estimate, master.lower_bound)
                )
            empty = master.status is OptimizationStatus.INFEASIBLE
            contradiction = (empty and math.isfinite(upper)) or (
                estimate is not None and estimate > upper
            )
            lower = estimate if certified and not empty and not contradiction else None
            completed += 1
            record = OuterApproximationIteration(
                iteration=completed,
                point=best,
                objective_value=value,
                constraints=witness,
                master=master,
                feasibility_search=not feasible,
                lower_bound=lower,
            )
            history.append(record)
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(record):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if master.status is OptimizationStatus.STOPPED:
                status = master.status
                message = "Stopped by the master callback."
                break
            if certified and contradiction:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The master contradicts a feasible observation."
                break
            if certified and empty:
                status = OptimizationStatus.INFEASIBLE
                message = "The checked master excludes every feasible design."
                break
            absolute, relative = checked_gaps(upper, estimate)
            small_gap = (absolute is not None and absolute <= options.absolute_gap) or (
                relative is not None and relative <= options.relative_gap
            )
            if certified and small_gap:
                status = OptimizationStatus.OPTIMAL
                message = "The checked global gap meets the tolerance."
                break
            if master.status is OptimizationStatus.MAX_ITERATIONS:
                status = master.status
                message = "The master reached its node limit."
                break
            proposal = master.point[:-1]
            if (
                not certified
                and small_gap
                and master.status is OptimizationStatus.OPTIMAL
                and np.array_equal(proposal[integers], best[integers])
            ):
                # The estimated gap alone cannot justify even local convergence.
                lo[integers] = hi[integers] = best[integers]
                incumbent = replace(continuous, initial_design=best, bounds=Bounds(lo, hi))
                checked = _constrained_result(
                    incumbent,
                    best,
                    value,
                    value,
                    witness,
                    history,
                    OptimizationStatus.CONVERGED,
                    "The incumbent integers repeated with a small estimated gap and a "
                    "stationary continuous design.",
                    evaluator,
                    n_iterations=completed,
                    gradient_function=gradient_function,
                    jacobian_function=jacobian_function,
                    stationarity=StationarityOptions(),
                )
                if checked.status is not OptimizationStatus.STALLED or tuple(proposal) in visited:
                    status, message = checked.status, checked.message
                    evidence = checked.stationarity_evidence
                    break
            if not master.feasible or tuple(proposal) in visited:
                status = OptimizationStatus.STALLED
                message = "The master supplied no new design."
                break
    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = f"The evaluation budget denied a {error.callback_kind} batch."
    except LinearWitnessError as error:
        status = OptimizationStatus.NUMERICAL_ERROR
        message = str(error)
        value = math.nan
    except _CutOverflowError as error:
        status = OptimizationStatus.NUMERICAL_ERROR
        message = str(error)

    absolute, relative = checked_gaps(upper, lower)
    return OuterApproximationResult(
        problem=problem,
        initial_point=start,
        initial_objective_value=initial_value,
        point=best,
        objective_value=value,
        final_constraints=witness,
        status=status,
        success=status in (OptimizationStatus.OPTIMAL, OptimizationStatus.CONVERGED),
        message=message,
        n_iterations=completed,
        history=tuple(history),
        local_runs=tuple(runs),
        feasibility_runs=tuple(feasibility_runs),
        lower_bound=lower,
        absolute_gap=absolute,
        relative_gap=relative,
        heuristic_gap=None if certified else checked_gaps(upper, estimate)[0],
        stationarity_evidence=evidence,
        counts=EvaluationCounts(
            gradient=evaluator.gradient_evaluations,
            hessian=evaluator.hessian_evaluations,
            subproblems=evaluator.subproblem_evaluations,
        ),
    )
