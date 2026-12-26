# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Nonlinear branch-and-bound for mixed-integer optimization.

Each node relaxes the integer coordinates to continuous intervals.
The continuous optimizer suggests a design. The search checks rounded
designs against the original constraints. It visits the nearer child
first after splitting the most fractional integer coordinate. An integral
local solution can miss better assignments. Until a bound rules them out,
the method bisects the widest remaining integer range in that case.

For a convex objective and convex inequalities, the tangent plane of each
function underestimates it. Equalities must be affine. Write L for the
objective plus a nonnegative weighted sum of inequality residuals. Each
equality contributes two inequalities. Subtract each row's feasibility
tolerance from its residual. Then L is convex and never exceeds the
objective on feasible designs. At any relaxation point x, a lower bound is

    L(x) + min_z grad L(x) @ (z - x).

The minimum uses the lower endpoint of each positive slope and the upper
endpoint of each negative slope. An infinite descending endpoint gives
no finite bound. A linear program on the tangent planes suggests the
weights. A positive minimum of the weighted constraints alone excludes
the node. These checks use exact arithmetic on the supplied binary values
and derivatives. An incumbent must pass both the model's feasibility test
and an exact check of its linear rows. The bounds require deterministic,
accurate callbacks. At a leaf,
a nearly flat constraint can give a weak tangent. The search also checks
the starting tangent if the endpoint leaves a gap.

The smallest bound over pending nodes and finished leaves bounds the
whole problem. A small stationarity residual cannot replace this bound.
Without checked bounds, the search visits every integer assignment within
its budget. A local optimizer can still miss a better continuous design.
See Gupta and Ravindran (1985) and Leyffer (2001).

Examples
--------
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0] - 1.4)**2, [0], [0], [3], integer_variables=[0])
>>> result = nonlinear_branch_and_bound(
...     problem, options=NonlinearBranchAndBoundOptions(assume_convex=True),
...     gradient_function=lambda scalar, x: 2 * (x - 1.4))
>>> result.point.tolist(), result.status.value
([1.0], 'optimal')
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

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
    tangent_bound,
)
from designoptpy.point.methods.constrained import (
    JacobianFunction,
    StationarityOptions,
    _constrained_result,
)
from designoptpy.point.problem import (
    Bounds,
    ConstraintValues,
    OptimizationProblem,
)
from designoptpy.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    EvaluationBudgetExceededError,
    EvaluationCounts,
    OptimizationStatus,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class NonlinearBranchAndBoundOptions(_SearchOptions):
    """Controls for :func:`nonlinear_branch_and_bound`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    assume_convex : bool, default=False
        Assert convexity of the scalar objective and inequalities, and affine equalities.
        A false assertion can discard a better solution and invalidate the gap.
    local_solver : {"sqp", "interior-point"}, default="sqp"
        Continuous solver for every node, including fixed integer assignments.
    local_options : SqpOptions | InteriorPointOptions | None, default=None
        Controls for that solver. None selects its defaults. The outer options
        set the evaluation policy and row budget for the entire tree.
    absolute_gap, relative_gap : float, defaults 1e-5 and 1e-6
        Finite nonnegative gap limits. Either limit can close the search.
        Tradeoff: larger limits can save nodes but permit a larger objective error.
    max_iterations : int, default=1000
        Maximum number of nodes, at least zero.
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

    assume_convex: bool = False

    def __post_init__(self) -> None:
        """Validate all controls before calling the model."""
        if not isinstance(self.assume_convex, bool):
            raise TypeError("assume_convex must be a boolean.")
        _SearchOptions.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class NonlinearBranchAndBoundIteration(ConstrainedIteration):
    """One completed node and the incumbent, or the initial design before feasibility.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    depth : int
        Number of splits from the root.
    open_nodes : int
        Number of nodes still awaiting a solve.
    node_bound : float | None
        Checked lower bound of this node, including any inherited bound.
        None when unavailable.
    excluded : bool
        True when a checked combination of constraints excludes the node.
    lower_bound : float | None
        Global lower bound after processing this node, when available.
    """

    depth: int
    open_nodes: int
    node_bound: float | None
    excluded: bool
    lower_bound: float | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class NonlinearBranchAndBoundResult(ConstrainedOptimizationResult):
    """Best feasible design or, before feasibility, the initial design.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    final_constraints : ConstraintValues | None
        None if the initial observation was incomplete. A linear violation
        outside the float64 range gives NUMERICAL_ERROR, a NaN returned
        objective and unknown feasibility. The initial objective stays available.
    local_runs : tuple[LocalRunRecord, ...]
        Every node solve in visit order, including interrupted and unsuccessful solves.
    lower_bound : float | None
        Checked global lower bound. None if any part of the tree lacks a bound.
    absolute_gap, relative_gap : float | None
        Incumbent objective minus lower bound, and this difference divided
        by the larger of one and the absolute incumbent objective. Each gap
        is rounded up. None means unavailable. OPTIMAL requires a checked
        gap within tolerance. INFEASIBLE requires proof for the entire tree.
    heuristic_gap : float | None
        Nonnegative difference from the lowest feasible relaxation objective
        seen. None without both observations or if the difference overflows.
        This estimate never prunes a node or certifies optimality.
    stationarity_evidence : StationarityEvidence | None
        CONVERGED requires a completed tree and a passed stationarity check
        with integers fixed at the incumbent. It gives no global guarantee.
        STALLED indicates a failed check or an unresolved certified gap.
        NO_FEASIBLE_STEP leaves feasibility undecided.
    """

    local_runs: tuple[LocalRunRecord, ...]
    lower_bound: float | None
    absolute_gap: float | None
    relative_gap: float | None
    heuristic_gap: float | None


@dataclass(slots=True)
class _Node:
    bounds: Bounds
    start: FloatArray
    depth: int = 0
    lower: float = -math.inf


def _children(node: _Node, integers: IntArray, point: FloatArray, lower: float) -> list[_Node]:
    """Return two disjoint integer ranges, with the nearer child last on the stack."""
    lo, hi = node.bounds.lower, node.bounds.upper
    free = integers[lo[integers] < hi[integers]]
    if not len(free):
        return []
    fractions = np.abs(point[free] - np.rint(point[free]))
    if np.any(fractions):
        j = int(free[np.argmax(fractions)])
        split = math.floor(point[j])
    else:
        j = int(free[np.argmax(hi[free] - lo[free])])
        split = (int(lo[j]) + int(hi[j])) // 2
    left, right = hi.copy(), lo.copy()
    left[j], right[j] = split, split + 1
    children = [
        _Node(box, box.clip(point)[0], node.depth + 1, lower)
        for box in (Bounds(lo, left), Bounds(right, hi))
    ]
    if point[j] - split <= 0.5:
        children.reverse()
    return children


def _gap_met(upper: float, lower: float | None, options: NonlinearBranchAndBoundOptions) -> bool:
    """Test both finite gaps without weakening either tolerance by rounding."""
    absolute, relative = checked_gaps(upper, lower)
    return (absolute is not None and absolute <= options.absolute_gap) or (
        relative is not None and relative <= options.relative_gap
    )


def nonlinear_branch_and_bound(
    problem: OptimizationProblem,
    *,
    options: NonlinearBranchAndBoundOptions | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
) -> NonlinearBranchAndBoundResult:
    """Search integer assignments with continuous nonlinear relaxations.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One start and at least one integer variable. Integer bounds must lie
        in [-2**53, 2**53]. The callbacks must accept fractional coordinates.
    options : NonlinearBranchAndBoundOptions | None
        None uses the defaults.
    gradient_function : GradientFunction | None
        Exact objective gradient (scalar, point) with one entry per variable.
    jacobian_function : JacobianFunction | None
        Exact (problem, point) callback returning inequality and equality
        Jacobians with one row per residual, linear rows first.

    Returns
    -------
    NonlinearBranchAndBoundResult
        The search uses checked bounds for pruning and OPTIMAL only with
        assume_convex=True and exact first derivatives. Missing derivatives
        use finite differences, except for known linear rows. A local
        convergence status alone supplies no bound.

    Raises
    ------
    TypeError, ValueError
        The problem, options or callback outputs violate these requirements.
    """
    controls = NonlinearBranchAndBoundOptions() if options is None else options
    if not isinstance(controls, NonlinearBranchAndBoundOptions):
        raise TypeError("options must be NonlinearBranchAndBoundOptions.")
    if not problem.has_integer_variables:
        raise ValueError("nonlinear_branch_and_bound requires integer_variables.")
    if len(problem.initial_design) != 1:
        raise ValueError("nonlinear_branch_and_bound requires exactly one initial design.")
    integers = np.asarray(problem.integer_variables)
    if np.any(problem.bounds.lower[integers] < -(2**53)) or np.any(
        problem.bounds.upper[integers] > 2**53
    ):
        raise ValueError("Integer bounds must be finite and within [-2**53, 2**53].")
    result = _search(
        with_row_cap(problem, controls.max_evaluations),
        options=controls,
        caller=problem,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
    )
    return replace(result, problem=problem)


@account_evaluations
def _search(
    problem: OptimizationProblem,
    *,
    options: NonlinearBranchAndBoundOptions,
    caller: OptimizationProblem,
    gradient_function: GradientFunction | None,
    jacobian_function: JacobianFunction | None,
) -> NonlinearBranchAndBoundResult:
    integers = np.asarray(problem.integer_variables)
    start = problem.initial_design[0]
    lo, hi = problem.bounds.lower.copy(), problem.bounds.upper.copy()
    lo[integers], hi[integers] = np.ceil(lo[integers]), np.floor(hi[integers])
    pending = [_Node(Bounds(lo, hi), start)]
    # A missing leaf bound acts as minus infinity. A proven empty node
    # contributes nothing to the minimum over the remaining assignments.
    finished_lower = math.inf
    lower: float | None = None
    estimate = math.inf
    best = start
    initial_value = value = math.nan
    upper = math.inf
    witness: ConstraintValues | None = None
    history: list[ConstrainedIteration] = []
    runs: list[LocalRunRecord] = []
    completed = 0
    evidence = None
    evaluator = ObjectiveEvaluator(
        replace(problem, constraints=None, linear_constraints=None), options.evaluation
    )
    if jacobian_function is None and problem.constraints is None:
        jacobian_function = linear_jacobians
    check_bounds = (
        options.assume_convex and gradient_function is not None and jacobian_function is not None
    )
    status = OptimizationStatus.MAX_ITERATIONS
    message = "The search reached the node limit."
    try:
        initial_value = value = evaluator.scalar(start)
        witness = checked_linear_witness(
            problem.linear_constraints, start, problem.evaluate_constraints(start)
        )
        if witness.feasible()[0] and math.isfinite(value):
            upper = value
        while pending and completed < options.max_iterations:
            node = pending[-1]
            relaxation = replace(
                problem, bounds=node.bounds, initial_design=node.start, integer_variables=None
            )
            local = solve_relaxation(
                relaxation,
                solver=options.local_solver,
                local_options=options.local_options,
                evaluation=options.evaluation,
                gradient_function=gradient_function,
                jacobian_function=jacobian_function,
                caller_problem=caller,
            )
            runs.append(LocalRunRecord(node.start, local, local.counts))
            evaluator.gradient_evaluations += local.counts.gradient or 0
            evaluator.hessian_evaluations += local.counts.hessian or 0
            evaluator.subproblem_evaluations += 1

            # Only integral designs with their own residuals can improve the incumbent.
            point = local.point
            constraints = local.final_constraints
            objective = local.objective_value
            integral = bool(problem.domain_contains(point)[0])
            if (
                local.feasible
                and constraints is not None
                and math.isfinite(objective)
                and linear_feasible(problem.linear_constraints, point)
            ):
                estimate = min(estimate, objective)
                if integral and objective < upper:
                    best, value, witness = point, objective, constraints
                    upper = value
            if local.status is OptimizationStatus.MAX_EVALUATIONS:
                status = local.status
                message = "The evaluation budget interrupted a continuous relaxation."
                break
            if constraints is None or not node.bounds.contains(point)[0]:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The relaxation returned no usable design and residuals."
                break
            if not integral:
                rounded = problem.project(point)[0]
                trial = evaluator.scalar(rounded)
                if (
                    math.isfinite(trial)
                    and trial < upper
                    and linear_feasible(problem.linear_constraints, rounded)
                ):
                    residuals = problem.evaluate_constraints(rounded)
                    if residuals.feasible()[0]:
                        best, value, witness = rounded, trial, residuals
                        upper = value

            # Local status never enters the lower bound. Reuse an exact
            # linearization only at the same endpoint.
            node_lower = node.lower
            excluded = False
            if check_bounds and math.isfinite(objective):
                stationarity = local.stationarity_evidence
                derivatives = stationarity.linearization if stationarity is not None else None
                leaf = np.all(node.bounds.lower[integers] == node.bounds.upper[integers])
                tangents = [(point, objective)]
                if (
                    leaf
                    and problem.constraints is not None
                    and not np.array_equal(point, node.start)
                    and math.isfinite(local.initial_objective_value)
                ):
                    tangents.append((node.start, local.initial_objective_value))
                for anchor, cost in tangents:
                    residuals = (
                        constraints if anchor is point else problem.evaluate_constraints(anchor)
                    )
                    if derivatives is None or not np.array_equal(derivatives.point, anchor):
                        derivatives = linearize(
                            relaxation,
                            evaluator,
                            anchor,
                            cost,
                            residuals,
                            DerivativePolicy(),
                            gradient_function,
                            jacobian_function,
                        )
                    if residuals.inequality.size or residuals.equality.size:
                        evaluator.subproblem_evaluations += 1
                    bound, excluded = tangent_bound(
                        node.bounds,
                        cost,
                        residuals,
                        derivatives,
                        linear_constraints=problem.linear_constraints,
                    )
                    if bound is not None:
                        node_lower = max(node_lower, bound)
                    if excluded or node_lower >= upper or _gap_met(upper, node_lower, options):
                        break

            pending.pop()
            if not excluded:
                children = (
                    _children(node, integers, point, node_lower) if node_lower < upper else []
                )
                if children:
                    pending.extend(children)
                else:
                    finished_lower = min(finished_lower, node_lower)
            # An improved incumbent can also close siblings with inherited bounds.
            while pending and pending[-1].lower >= upper:
                finished_lower = min(finished_lower, pending.pop().lower)
            minimum = min(finished_lower, min((n.lower for n in pending), default=math.inf))
            lower = minimum if math.isfinite(minimum) else None
            completed += 1
            record = NonlinearBranchAndBoundIteration(
                iteration=completed,
                point=best,
                objective_value=value,
                constraints=witness,
                depth=node.depth,
                open_nodes=len(pending),
                node_bound=node_lower if math.isfinite(node_lower) else None,
                excluded=excluded,
                lower_bound=lower,
            )
            history.append(record)
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(record):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if minimum > upper:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The lower bound contradicts a feasible observation."
                lower = None
                break
            if _gap_met(upper, lower, options):
                status = OptimizationStatus.OPTIMAL
                message = "The checked global gap meets the tolerance."
                break
            if not pending:
                if minimum == math.inf:
                    status = OptimizationStatus.INFEASIBLE
                    message = "Checked constraint combinations exclude every assignment."
                elif not math.isfinite(upper):
                    status = OptimizationStatus.NO_FEASIBLE_STEP
                    message = "No local solve found a feasible integer assignment."
                elif check_bounds:
                    status = OptimizationStatus.STALLED
                    message = "The search finished with no closed global gap."
                else:
                    # Check the final assignment independently of the local status.
                    lo[integers] = hi[integers] = best[integers]
                    fixed = replace(
                        problem, bounds=Bounds(lo, hi), initial_design=best, integer_variables=None
                    )
                    checked = _constrained_result(
                        fixed,
                        best,
                        value,
                        value,
                        witness,
                        history,
                        OptimizationStatus.CONVERGED,
                        "The tree is complete and the continuous stationarity check passed.",
                        evaluator,
                        n_iterations=completed,
                        gradient_function=gradient_function,
                        jacobian_function=jacobian_function,
                        stationarity=StationarityOptions(),
                    )
                    status, message = checked.status, checked.message
                    evidence = checked.stationarity_evidence
    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = f"The evaluation budget denied a {error.callback_kind} batch."
    except LinearWitnessError as error:
        status = OptimizationStatus.NUMERICAL_ERROR
        message = str(error)
        # The rounded observation cannot qualify the returned design.
        value = math.nan

    absolute, relative = checked_gaps(upper, lower)
    difference = upper - estimate
    return NonlinearBranchAndBoundResult(
        problem=problem,
        initial_point=start,
        initial_objective_value=initial_value,
        point=best,
        objective_value=value,
        final_constraints=witness,
        status=status,
        success=status in (OptimizationStatus.CONVERGED, OptimizationStatus.OPTIMAL),
        message=message,
        n_iterations=completed,
        history=tuple(history),
        local_runs=tuple(runs),
        lower_bound=lower,
        absolute_gap=absolute,
        relative_gap=relative,
        heuristic_gap=max(0.0, difference) if math.isfinite(difference) else None,
        stationarity_evidence=evidence,
        counts=EvaluationCounts(
            gradient=evaluator.gradient_evaluations,
            hessian=evaluator.hessian_evaluations,
            subproblems=evaluator.subproblem_evaluations,
        ),
    )
