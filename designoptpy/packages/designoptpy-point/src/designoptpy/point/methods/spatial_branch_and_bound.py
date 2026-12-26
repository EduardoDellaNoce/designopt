# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Spatial branch-and-bound with alphaBB convex underestimators.

On a box [l, u], add alpha times the sum of (x_i - l_i)(x_i - u_i)
to a twice continuously differentiable function. This term is nonpositive
for nonnegative alpha. It raises every Hessian eigenvalue by twice alpha.
If m bounds the least eigenvalue from below throughout the box, choosing
alpha = max(0, -m/2) therefore gives a convex underestimator.

Apply this construction to the scalar objective, every nonlinear inequality,
and each sign of every nonlinear equality. Both signs keep the original
tolerance. Linear rows stay unchanged. A continuous solver proposes a tangent
point. The supporting planes give a lower bound by the Lagrangian check in
:mod:`~designoptpy.point.methods.nonlinear_branch_and_bound`. The bound uses
exact arithmetic on the supplied binary values and derivatives. It covers
slope rounding errors over the whole box. A local solve on the original rows
with rounded integers fixed searches for a feasible upper bound.

The tree visits the lowest inherited bound first. It bisects the widest
unfixed integer range, then the widest continuous interval. Reducing the
widths reduces the maximum correction when curvature stays bounded.
A Hessian sample can miss negative curvature. Estimated shifts can guide
a local search but cannot justify pruning or a global certificate.
See Androulakis, Maranas and Floudas (1995) and Adjiman et al. (1998).

Examples
--------
>>> from designoptpy.point import OptimizationProblem
>>> from designoptpy.point.intervals import Interval
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: -x[:, 0]**2, [1], [-1], [1])
>>> result = spatial_branch_and_bound(
...     problem, gradient_function=lambda scalar, x: -2*x,
...     interval_hessians=lambda box: [[[Interval(-2, -2)]]])
>>> result.status.value, result.lower_bound
('optimal', -1.0)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from heapq import heappop, heappush

import numpy as np

from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.differentiation import DerivativePolicy
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.methods._barrier import linearize
from designoptpy.point.methods._gap import checked_gaps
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
from designoptpy.point.methods._spatial_relaxation import (
    _AlphaBB,
    _checked_bound,
    _IntervalHessians,
    _relax,
    _relaxed_derivatives,
    _shifts,
)
from designoptpy.point.methods.constrained import JacobianFunction
from designoptpy.point.problem import Bounds, ConstraintValues, OptimizationProblem
from designoptpy.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    EvaluationBudgetExceededError,
    EvaluationCounts,
    OptimizationStatus,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class SpatialBranchAndBoundOptions(_SearchOptions):
    """Controls for :func:`spatial_branch_and_bound`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    local_solver : {"sqp", "interior-point"}, default="sqp"
        Continuous solver for the relaxation and the original functions.
    local_options : SqpOptions | InteriorPointOptions | None, default=None
        Options of that solver, or None for its defaults. The outer options
        set the evaluation policy and row budget for the entire tree.
    absolute_gap, relative_gap : float, defaults 1e-5 and 1e-6
        Finite nonnegative gap limits. Either limit can close the search.
        Tradeoff: larger limits can save nodes but permit a larger objective error.
    max_iterations : int, default=100
        Maximum number of boxes, at least zero.
    max_evaluations : int, default=100000
        Maximum combined objective and nonlinear constraint rows, at least zero.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Only the scalarizer can change. All constraints remain explicit.
    history_stride : int, default=1
        Keep the first, latest and every such iteration. At least one.
    history_limit : int | None, default=None
        Maximum retained iterations, at least zero. None imposes no limit.
        Local results remain available. Use local_options to limit their histories.
    stop_callback : StopCallback | None, default=None
        Receives every completed node. True stops before the gap test.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type, value or combination.
    """

    max_iterations: int = 100


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SpatialBranchAndBoundIteration(ConstrainedIteration):
    """One processed box and the best feasible observation, or the start before feasibility.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    bounds : Bounds
        Box before the split.
    depth, open_nodes : int
        Number of splits from the root and number of pending boxes.
    alpha : FloatArray
        Shifts for the objective, nonlinear inequalities, equalities and negated
        equalities, in that order. Unavailable curvature or an overflowing
        correction uses zero as an estimate.
    node_bound : float | None
        Checked lower bound including inheritance. None if unavailable or excluded.
    excluded : bool
        True when a checked combination of constraint planes excludes this box.
    lower_bound : float | None
        Checked global lower bound after processing this box, when available.
    """

    bounds: Bounds
    depth: int
    open_nodes: int
    alpha: FloatArray
    node_bound: float | None
    excluded: bool
    lower_bound: float | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SpatialBranchAndBoundResult(ConstrainedOptimizationResult):
    """Best feasible observation, or the initial design before feasibility.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    relaxation_runs, local_runs : tuple[LocalRunRecord, ...]
        Continuous solves on the shifted and original functions respectively,
        each in visit order. Excluded or interrupted nodes can lack a local run.
        Each run keeps its own problem, status and evidence.
    bound_rigorous : bool
        True when all processed boxes have checked bounds or exclusion proofs.
        A missing enclosure or first derivative clears this flag for the search.
        INFEASIBLE requires exclusion of the whole domain. STALLED means no
        remaining box can split. A local status gives no global evidence.
    lower_bound : float | None
        Checked global objective lower bound. None if unavailable or infeasible.
    absolute_gap, relative_gap : float | None
        Incumbent objective minus lower bound, and this difference divided
        by the larger of one and the absolute incumbent objective. Each gap
        rounds up. None means unavailable. OPTIMAL requires a checked gap
        within tolerance.
    """

    relaxation_runs: tuple[LocalRunRecord, ...]
    local_runs: tuple[LocalRunRecord, ...]
    bound_rigorous: bool
    lower_bound: float | None
    absolute_gap: float | None
    relative_gap: float | None


def _restore_spatial_callbacks(
    result: SpatialBranchAndBoundResult, problem: OptimizationProblem
) -> SpatialBranchAndBoundResult:
    """Rebuild retained relaxations without counting or logging later model calls."""
    runs = []
    for run in result.relaxation_runs:
        saved = run.result.problem
        model = saved.objective
        assert isinstance(model, _AlphaBB)
        original = replace(
            saved,
            bounds=model.evaluator.problem.bounds,
            objective=problem.objective,
            constraints=problem.constraints,
        )
        relaxed = _relax(original, model.evaluator.options, model.alpha)
        restored = replace(relaxed, bounds=saved.bounds)
        runs.append(replace(run, result=replace(run.result, problem=restored)))
    return replace(result, relaxation_runs=tuple(runs))


def _children(bounds: Bounds, integers: IntArray) -> tuple[Bounds, ...]:
    """Bisect an integer range exactly, then a continuous interval with an interior float."""
    lo, hi = bounds.lower, bounds.upper
    left, right = hi.copy(), lo.copy()
    free = integers[lo[integers] < hi[integers]]
    if free.size:
        j = int(free[np.argmax(hi[free] - lo[free])])
        split = (int(lo[j]) + int(hi[j])) // 2
        left[j], right[j] = split, split + 1
    else:
        with np.errstate(over="ignore", under="ignore"):
            center = lo / 2 + hi / 2
            candidates = np.flatnonzero((lo < center) & (center < hi))
            if not candidates.size:
                return ()
            j = int(candidates[np.argmax(bounds.width[candidates])])
        left[j] = right[j] = center[j]
    return Bounds(lo, left), Bounds(right, hi)


def _probe_box(node: OptimizationProblem) -> Bounds:
    """Keep local three-point probes inside the offset tolerance of differentiation.py."""
    box = node.bounds
    scale = np.maximum(np.abs(box.lower), np.abs(box.upper))
    # A one-sided stencil can have a step of just one quarter of the width.
    # One unit of rounding then needs at least 1e6 such units in the step.
    with np.errstate(over="ignore", under="ignore"):
        spacing = scale - np.nextafter(scale, 0)
        narrow = (box.width > 0) & (box.width < 4e6 * spacing)
    if not np.any(narrow):
        return box
    lo, hi = box.lower.copy(), box.upper.copy()
    lo[narrow] = hi[narrow] = node.initial_design[0, narrow]
    return Bounds(lo, hi)


def spatial_branch_and_bound(
    problem: OptimizationProblem,
    *,
    options: SpatialBranchAndBoundOptions | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
    interval_hessians: _IntervalHessians | None = None,
) -> SpatialBranchAndBoundResult:
    """Minimize a smooth, possibly nonconvex objective on a finite box.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One start. Integer bounds must lie in [-2**53, 2**53]. Callbacks must
        accept fractional coordinates. A certificate assumes exact deterministic
        scalarized values, residuals and first derivatives throughout the box.
    options : SpatialBranchAndBoundOptions | None
        None uses the defaults.
    gradient_function : GradientFunction | None
        Exact gradient of the scalar objective, called as (scalar, point).
    jacobian_function : JacobianFunction | None
        Exact (problem, point) callback returning inequality and equality
        Jacobians with one row per residual, linear rows first.
    interval_hessians : callable | None
        Receives a tuple of Interval coordinates. Return a sequence of square
        Interval matrices enclosing the Hessians throughout this box, one for
        the scalar objective, then each nonlinear inequality, then each nonlinear
        equality. Each matrix has one row and column per variable.

    Returns
    -------
    SpatialBranchAndBoundResult
        Missing callbacks use finite differences, except for known linear rows.
        Any such estimate prevents certification. The Hessian counter includes
        one interval or finite-difference batch per box. Local solves and
        Hessian estimates fix coordinates too narrow for reliable probes.
        The certificate and branching still cover the full box.

    Raises
    ------
    TypeError, ValueError
        The options, problem or callback outputs violate these requirements.
    """
    controls = SpatialBranchAndBoundOptions() if options is None else options
    if not isinstance(controls, SpatialBranchAndBoundOptions):
        raise TypeError("options must be SpatialBranchAndBoundOptions.")
    if len(problem.initial_design) != 1:
        raise ValueError("spatial_branch_and_bound requires exactly one initial design.")
    lo, hi = problem.bounds.lower, problem.bounds.upper
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("spatial_branch_and_bound requires finite bounds.")
    integers = np.asarray(problem.integer_variables)
    if np.any(lo[integers] < -(2**53)) or np.any(hi[integers] > 2**53):
        raise ValueError("Integer bounds must lie within [-2**53, 2**53].")
    result = _search(
        with_row_cap(problem, controls.max_evaluations),
        options=controls,
        caller=problem,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
        interval_hessians=interval_hessians,
    )
    return _restore_spatial_callbacks(replace(result, problem=problem), problem)


@account_evaluations
def _search(
    problem: OptimizationProblem,
    *,
    options: SpatialBranchAndBoundOptions,
    caller: OptimizationProblem,
    gradient_function: GradientFunction | None,
    jacobian_function: JacobianFunction | None,
    interval_hessians: _IntervalHessians | None,
) -> SpatialBranchAndBoundResult:
    start = problem.initial_design[0]
    integers = np.asarray(problem.integer_variables)
    lo, hi = problem.bounds.lower.copy(), problem.bounds.upper.copy()
    lo[integers], hi[integers] = np.ceil(lo[integers]), np.floor(hi[integers])
    # Heap keys are the inherited bound and insertion order. Equal bounds
    # visit boxes breadth first, including searches without certified bounds.
    pending = [(-math.inf, 0, Bounds(lo, hi), 0)]
    finished_lower = math.inf
    lower: float | None = None
    best = start
    initial_value = value = math.nan
    upper = math.inf
    witness: ConstraintValues | None = None
    history: list[ConstrainedIteration] = []
    relaxations: list[LocalRunRecord] = []
    local_runs: list[LocalRunRecord] = []
    evaluator = ObjectiveEvaluator(
        replace(problem, constraints=None, linear_constraints=None), options.evaluation
    )

    def consider(x: FloatArray, objective: float, rows: ConstraintValues) -> None:
        """Only observations of the original functions can supply the upper bound."""
        nonlocal best, value, upper, witness
        if (
            math.isfinite(objective)
            and objective < upper
            and problem.domain_contains(x)[0]
            and rows.feasible()[0]
            and linear_feasible(problem.linear_constraints, x)
        ):
            best, value, upper, witness = x, objective, objective, rows

    def retain(runs: list[LocalRunRecord], solved: ConstrainedOptimizationResult) -> None:
        runs.append(LocalRunRecord(solved.initial_point, solved, solved.counts))
        evaluator.gradient_evaluations += solved.counts.gradient or 0
        evaluator.hessian_evaluations += solved.counts.hessian or 0
        evaluator.subproblem_evaluations += 1

    completed = 0
    rigorous = gradient_function is not None and interval_hessians is not None
    status = OptimizationStatus.MAX_ITERATIONS
    message = "The search reached the box limit."
    try:
        initial_value = value = evaluator.scalar(start)
        witness = checked_linear_witness(
            problem.linear_constraints, start, problem.evaluate_constraints(start)
        )
        consider(start, value, witness)
        gi, he = linear_jacobians(problem, start)
        inequalities = witness.inequality.size - len(gi)
        equalities = witness.equality.size - len(he)
        if jacobian_function is None:
            if inequalities or equalities:
                rigorous = False
            else:
                jacobian_function = linear_jacobians

        while pending and completed < options.max_iterations:
            inherited, _, box, depth = heappop(pending)
            with np.errstate(under="ignore"):
                center = box.clip(box.lower / 2 + box.upper / 2)[0]
            node = replace(
                problem,
                bounds=box,
                initial_design=center if depth else start,
                integer_variables=None,
            )
            probes = _probe_box(node)
            curvature_node = node if interval_hessians is not None else replace(node, bounds=probes)
            alpha, enclosed = _shifts(
                curvature_node, evaluator, interval_hessians, inequalities, equalities
            )
            rigorous = rigorous and enclosed
            relaxed = _relax(node, options.evaluation, alpha)
            gradient, jacobian = _relaxed_derivatives(
                node, relaxed, gradient_function, jacobian_function
            )
            proposal = solve_relaxation(
                replace(relaxed, bounds=probes),
                solver=options.local_solver,
                local_options=options.local_options,
                gradient_function=gradient,
                jacobian_function=jacobian,
            )
            retain(relaxations, proposal)
            if proposal.status is OptimizationStatus.MAX_EVALUATIONS:
                status = proposal.status
                message = "The evaluation budget interrupted a relaxation."
                break
            point = proposal.point
            if not box.contains(point)[0]:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The relaxation returned a point outside the box."
                break

            # Rebuild the supporting planes from the original observations.
            objective = evaluator.scalar(point)
            rows = node.evaluate_constraints(point)
            consider(point, objective, rows)
            excluded = False
            node_lower = inherited
            if rigorous and math.isfinite(objective):
                derivatives = linearize(
                    node,
                    evaluator,
                    point,
                    objective,
                    rows,
                    DerivativePolicy(),
                    gradient_function,
                    jacobian_function,
                )
                if rows.inequality.size or rows.equality.size:
                    evaluator.subproblem_evaluations += 1
                bound, excluded = _checked_bound(node, objective, rows, derivatives, alpha)
                if bound is not None:
                    node_lower = max(inherited, bound)
                elif not excluded:
                    rigorous = False
            else:
                rigorous = False

            # Optimize the true objective with a fixed integer assignment.
            if not excluded:
                rounded = problem.project(point)[0]
                left, right = probes.lower.copy(), probes.upper.copy()
                left[integers] = right[integers] = rounded[integers]
                fixed = replace(node, bounds=Bounds(left, right), initial_design=rounded)
                local = solve_relaxation(
                    fixed,
                    solver=options.local_solver,
                    local_options=options.local_options,
                    evaluation=options.evaluation,
                    gradient_function=gradient_function,
                    jacobian_function=jacobian_function,
                    caller_problem=caller,
                )
                retain(local_runs, local)
                if local.final_constraints is not None:
                    consider(local.point, local.objective_value, local.final_constraints)
                if local.status is OptimizationStatus.MAX_EVALUATIONS:
                    status = local.status
                    message = "The evaluation budget interrupted a local solve."
                    break
                children = _children(box, integers) if node_lower < upper or not rigorous else ()
                if children:
                    for index, child in enumerate(children, start=1):
                        heappush(pending, (node_lower, 2 * completed + index, child, depth + 1))
                else:
                    finished_lower = min(finished_lower, node_lower)

            minimum = min(finished_lower, pending[0][0] if pending else math.inf)
            contradiction = rigorous and (
                minimum > upper
                or (
                    math.isfinite(upper)
                    and bool(box.contains(best)[0])
                    and (excluded or node_lower > upper)
                )
            )
            rigorous = rigorous and not contradiction
            lower = minimum if rigorous and math.isfinite(minimum) else None
            completed += 1
            record = SpatialBranchAndBoundIteration(
                iteration=completed,
                point=best,
                objective_value=value,
                constraints=witness,
                bounds=box,
                depth=depth,
                open_nodes=len(pending),
                alpha=alpha,
                node_bound=node_lower if rigorous and not excluded else None,
                excluded=excluded and rigorous,
                lower_bound=lower,
            )
            history.append(record)
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(record):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if contradiction:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The checked lower bound contradicts a feasible observation."
                break
            absolute, relative = checked_gaps(upper, lower)
            if (absolute is not None and absolute <= options.absolute_gap) or (
                relative is not None and relative <= options.relative_gap
            ):
                status = OptimizationStatus.OPTIMAL
                message = "The checked global gap meets the tolerance."
                break
            if not pending:
                if rigorous and minimum == math.inf:
                    status = OptimizationStatus.INFEASIBLE
                    message = "Checked constraint combinations exclude every box."
                else:
                    status = OptimizationStatus.STALLED
                    message = "No box can split further."
    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = f"The evaluation budget denied a {error.callback_kind} batch."
    except LinearWitnessError as error:
        status = OptimizationStatus.NUMERICAL_ERROR
        message = str(error)
        value = math.nan

    rigorous = rigorous and completed > 0 and (lower is None or lower <= upper)
    if not rigorous:
        lower = None
    absolute, relative = checked_gaps(upper, lower)
    return SpatialBranchAndBoundResult(
        problem=problem,
        initial_point=start,
        initial_objective_value=initial_value,
        point=best,
        objective_value=value,
        final_constraints=witness,
        status=status,
        success=status is OptimizationStatus.OPTIMAL,
        message=message,
        n_iterations=completed,
        history=tuple(history),
        relaxation_runs=tuple(relaxations),
        local_runs=tuple(local_runs),
        bound_rigorous=rigorous,
        lower_bound=lower,
        absolute_gap=absolute,
        relative_gap=relative,
        counts=EvaluationCounts(
            gradient=evaluator.gradient_evaluations,
            hessian=evaluator.hessian_evaluations,
            subproblems=evaluator.subproblem_evaluations,
        ),
    )
