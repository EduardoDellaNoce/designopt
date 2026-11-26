# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Optimize component-family assignments and their shared continuous designs.

A component family assigns each product variant to a group; each group shares one component
design. The family problem is nested:

- the outer, discrete problem chooses the assignment;
- the inner, continuous problem chooses one design block per group at minimum family cost;
  each block lies in every member's region and satisfies the user constraints.

:func:`optimize_component_product_family_exhaustive` solves the inner problem for every requested
assignment. :func:`optimize_component_product_family_metaheuristic` lets an integer metaheuristic,
by default the genetic algorithm of :mod:`.assignment_genetic`, choose assignments and solves the
inner problem for each proposal. Without supplied bounds, both prepare each group with its common
bounds and a common-design witness as the start. The exhaustive route cost-solves every
assignment whose groups are not certified infeasible; the metaheuristic gives an assignment with
a failed group search infinite cost. A failed group search runs again at a later query, unless
``reuse_search_misses`` is set. Both verify the start and every solver
proposal against the exact bounds, region membership, the per-group and complete-family
constraints, the optional linear rows of each assignment, and a finite recomputed cost.
Canonical assignment labels make equivalent labelings share one inner solution within a call.
:func:`optimize_component_product_family_metaheuristic_runs` repeats the metaheuristic search
with one generator per run, and its runs share their solved assignments within that call.

Neither route proves a global optimum: a bounded common-design search can miss a feasible group,
and the default inner solver (SLSQP) is local.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from designoptpy.core.arrays import FloatArray, as_float_array
from designoptpy.core.evaluation import DeficitScoringPolicy
from designoptpy.sso.family.assignment_genetic import (
    AssignmentGeneticOptions,
    AssignmentMetaheuristic,
    AssignmentMetaheuristicResult,
    genetic_assignment_metaheuristic,
)
from designoptpy.sso.family.assignments import (
    AssignmentScheme,
    _validate_evaluation_budget,
    canonicalize_assignment,
    iter_assignment_schemes,
)
from designoptpy.sso.family.common_design import (
    CommonDesignFinder,
    CommonDesignOptions,
    _aggregate_region_scores,
    _check_variant_weight_width,
    _member_policy,
    _membership_signed,
    _memberships_and_scores,
    _SubsetSearch,
    _validate_variant_score_policy,
    component_cumulative_score,
)
from designoptpy.sso.family.polyhedral import (
    DEFAULT_FEASIBILITY_TOLERANCE,
    _validate_feasibility_tolerance,
)
from designoptpy.sso.family.search_adapters import (
    AssignmentLinearRows,
    BoundedOptimizer,
    LinearRows,
    _assignment_linear_rows,
    _family_constraint_values,
    _inequality_values,
    _remembered,
    _solve_bounded_subproblem,
    _validate_reuse_observations,
    scipy_bounded_optimizer,
)
from designoptpy.sso.family.search_state import (
    CERTIFIED_INFEASIBLE_GROUP_RESULT,
    ExhaustiveFamilyResult,
    FamilyConstraint,
    FamilyCostFunction,
    FamilyFinalStatus,
    FamilyOptimizationCandidate,
    FamilyStopReason,
    MetaheuristicFamilyResult,
    PatternKey,
    SearchDiagnostics,
    SubproblemEvidence,
    SubproblemResult,
    VariantConstraint,
    _retained,
)
from designoptpy.sso.regions import RegionQuery


def component_product_family_constraints(
    designs: ArrayLike,
    regions: Sequence[RegionQuery],
    assignment: AssignmentScheme,
    *,
    constraint_function: VariantConstraint | None = None,
    constraint_options: Mapping[str, object] | None = None,
    use_variant_score: bool = True,
    variant_score_policy: DeficitScoringPolicy | None = None,
) -> FloatArray:
    """Return the region-score and user-constraint columns of component-family designs.

    The function splits each design row into one block per assignment group. It reports the
    membership-signed cumulative score of each block for its members (see
    :func:`component_cumulative_score`), then each block's user inequality residuals. A score
    is at most zero exactly when every member region accepts the block, so a ranking score
    cannot hide a membership rejection. These are the per-group inequality columns that the
    cost workflows give the solver, before the complete-family inequalities.

    Parameters
    ----------
    designs : array_like
        Design rows; one row holds one block per group, in group-label order.
    regions : Sequence[RegionQuery]
        One region per product variant.
    assignment : AssignmentScheme
        Canonical group label of each variant.
    constraint_function : VariantConstraint | None
        Inequality residual array for one group block. Negative infinity is inactive; positive
        infinity rejects the block; NaN raises. A tuple raises ``TypeError``: equalities belong
        to ``family_constraint_function``.
    constraint_options : Mapping[str, object] | None
        Keyword arguments of ``constraint_function``.
    use_variant_score : bool
        Whether to apply the variant-score transform to the region scores.
    variant_score_policy : DeficitScoringPolicy | None, default=None
        Weights and rules of the variant score. ``deficit_weight`` is a scalar or one weight
        per product variant (per entry of ``regions``); each group column uses the weights of
        its members, in member order. ``None`` uses unit weights and the default rules. It
        requires ``use_variant_score=True``.

    Returns
    -------
    FloatArray
        One row per design: one score column per group, then the residual columns of every group.
        Values at or below zero are satisfied; infinite signals are kept.

    Raises
    ------
    TypeError
        A region lacks the required capabilities, the constraint function returns a tuple, or
        the policy has the wrong type.
    ValueError
        Designs, the assignment, region data, or residual shapes are invalid, or the policy comes
        with ``use_variant_score=False`` or has a weight width other than one and the variant
        count. The policy checks run before any region classification.

    Notes
    -----
    For three variants with the weights ``[1, 2, 3]`` and the assignment ``(0, 1, 0)``, the first
    group column scores the regions of variants 0 and 2 with the weights ``[1, 3]``, and the
    second column the region of variant 1 with the weight ``[2]``.
    """
    values = np.asarray(designs, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or np.any(~np.isfinite(values)):
        raise ValueError("designs must be a finite sample-major matrix")
    if len(assignment.groups) != len(regions):
        raise ValueError("assignment width must match the number of regions")
    if assignment.number_of_groups == 0 or values.shape[1] % assignment.number_of_groups:
        raise ValueError("design width must divide evenly into assignment groups")
    policy = _validate_variant_score_policy(variant_score_policy, use_variant_score)
    _check_variant_weight_width(policy, len(regions))
    width = values.shape[1] // assignment.number_of_groups
    constraint_kwargs = dict(constraint_options or {})
    score_parts: list[FloatArray] = []
    constraint_parts: list[FloatArray] = []
    for group, members in enumerate(assignment.memberships):
        block = values[:, group * width : (group + 1) * width]
        score_parts.append(
            component_cumulative_score(
                block,
                [regions[index] for index in members],
                use_variant_score=use_variant_score,
                variant_score_policy=_member_policy(policy, members),
            )[:, None]
        )
        if constraint_function is not None:
            extra_rows = [
                _inequality_values(
                    constraint_function(row, **constraint_kwargs), "constraint_function"
                )
                for row in block
            ]
            if extra_rows:
                size = extra_rows[0].size
                if any(row.size != size for row in extra_rows):
                    raise ValueError("constraint_function returned inconsistent row sizes")
                constraint_parts.append(np.vstack(extra_rows))
    return np.column_stack((*score_parts, *constraint_parts))


def optimize_component_product_family_exhaustive(
    cost_function: FamilyCostFunction,
    regions: Sequence[RegionQuery],
    *,
    optimizer: BoundedOptimizer | Callable[..., SubproblemResult] = scipy_bounded_optimizer,
    optimizer_options: Mapping[str, object] | None = None,
    assignment_schemes: Sequence[AssignmentScheme] | None = None,
    assignment_bounds: Sequence[tuple[ArrayLike, ArrayLike]] | None = None,
    initial_designs: Sequence[ArrayLike] | None = None,
    constraint_function: VariantConstraint | None = None,
    constraint_options: Mapping[str, object] | None = None,
    family_constraint_function: FamilyConstraint | None = None,
    family_constraint_options: Mapping[str, object] | None = None,
    linear_inequalities: AssignmentLinearRows | None = None,
    linear_equalities: AssignmentLinearRows | None = None,
    use_variant_score: bool = True,
    variant_score_policy: DeficitScoringPolicy | None = None,
    common_design: CommonDesignOptions | CommonDesignFinder | None = None,
    evaluation_budget: int | None = None,
    cancellation_function: Callable[[], bool] | None = None,
    feasibility_tolerance: float = DEFAULT_FEASIBILITY_TOLERANCE,
    reuse_observations: bool = True,
    reuse_search_misses: bool = False,
    keep_solver_output: bool = True,
    keep_evidence: bool = True,
) -> ExhaustiveFamilyResult:
    """Solve the shared-design subproblem of every requested component-family assignment.

    For each assignment, in order:

    1. The function reuses the result of an equivalent labeling processed earlier in this
       call.
    2. Without supplied bounds, the function prepares each group. A certified-infeasible group
       intersection makes the assignment unavailable without a solve. Otherwise the group
       bounds are its common bounds (declared bounds and membership boxes, see
       :func:`common_bounds`). The start block is the verified common-design witness when one
       is found, else the midpoint of those bounds. A search miss therefore does not skip the
       cost solve.
    3. The function runs the continuous optimizer. It then verifies the start and the proposal
       with the raw values. A point passes when it meets all of these checks:

       * exact bounds;
       * the linear rows of the assignment, when it has any: every residual finite, and each
         inequality and absolute equality residual at most ``feasibility_tolerance``;
       * every group block in all of its members' regions;
       * inequality residuals (the signed cumulative scores, the per-group residuals, and the
         complete-family inequalities) at most ``feasibility_tolerance``;
       * absolute complete-family equalities at most ``feasibility_tolerance``;
       * a finite recomputed cost.

       The proposal replaces the start only for a strictly lower recomputed cost.

    Exhaustive means traversal of the requested discrete assignments. It certifies neither a global
    optimum nor the infeasibility of rejected groups.

    Parameters
    ----------
    cost_function : FamilyCostFunction
        ``cost_function(design, assignment)`` returns the scalar family cost. ``design`` holds one
        region-width block per canonical group, in group-label order; see the layout below.
    regions : Sequence[RegionQuery]
        One region per product variant, with one shared variable order and width.
    optimizer : BoundedOptimizer | Callable[..., SubproblemResult]
        Continuous optimizer of the family cost; default SciPy SLSQP.
    optimizer_options : Mapping[str, object] | None
        Keyword arguments of ``optimizer``.
    assignment_schemes : Sequence[AssignmentScheme] | None
        Schemes in caller order; ``None`` enumerates every partition lazily.
    assignment_bounds : Sequence[tuple[array_like, array_like]] | None
        One ``(lower, upper)`` pair per explicit scheme, in the cost-function block layout.
        Supplied bounds replace the preparation of step 2; without ``initial_designs`` the start
        design is their midpoint. Final verification still applies.
    initial_designs : Sequence[array_like] | None
        One start vector per explicit scheme, in the block layout, inside its bounds.
    constraint_function : VariantConstraint | None
        Inequality residual array for one group block. Negative infinity is inactive; positive
        infinity rejects the design. A tuple raises ``TypeError``.
    constraint_options : Mapping[str, object] | None
        Keyword arguments of ``constraint_function``.
    family_constraint_function : FamilyConstraint | None, default=None
        Constraint of the complete packed design, called as
        ``family_constraint_function(design, assignment, **family_constraint_options)``. It
        returns an inequality array or an ``(inequality, equality)`` tuple, so it can couple the
        designs of different groups or depend on the assignment. The solver receives its
        equalities as equalities.
    family_constraint_options : Mapping[str, object] | None, default=None
        Keyword arguments of ``family_constraint_function``.
    linear_inequalities : Mapping[AssignmentScheme, tuple[array_like, array_like]] | None
        Linear rows ``A @ x <= b`` of the packed design of each canonical assignment: one block
        of region-width coordinates per group, in group-label order (the layout of the Notes).
        ``A`` needs one column per packed design variable, the region dimension times
        ``key.number_of_groups``, and one ``b`` per row. An assignment without an entry has no
        rows. The solver receives the rows as residual columns, and the verification applies
        them with ``feasibility_tolerance`` (reasons ``"nonfinite-linear-residual"`` and
        ``"linear-inequality"``). Rows that exclude every checked point give a search miss of
        the assignment, never a certificate. Default ``None``.
    linear_equalities : Mapping[AssignmentScheme, tuple[array_like, array_like]] | None
        Linear rows ``E @ x = e`` of the packed design of each canonical assignment, as
        ``linear_inequalities``; an absolute residual above ``feasibility_tolerance`` gives
        ``"linear-equality"``. Default ``None``.
    use_variant_score : bool, default=True
        Whether region scores use the variant-score transform. Membership is checked regardless.
    variant_score_policy : DeficitScoringPolicy | None, default=None
        Weights and rules of the variant score (see :func:`component_cumulative_score`), for the
        group coverage columns and the built-in common-design search. ``deficit_weight`` is a
        scalar or one weight per product variant; each group column and each subset search uses
        the weights of its members, in member order. Membership alone decides feasibility, so the
        policy changes the solver guidance, witnesses, and starts, never a feasibility decision.
        ``None`` uses unit weights and the default rules. It requires ``use_variant_score=True``.
        A custom scorer runs once per scored batch; the observation reuse assumes that it is
        deterministic.
    common_design : CommonDesignOptions | CommonDesignFinder | None
        Witness search of step 2: ``None`` for the default :func:`find_common_design`, its
        options, or a caller-supplied finder. The built-in search inherits ``constraint_function``,
        ``constraint_options``, ``use_variant_score``, ``variant_score_policy``, and
        ``feasibility_tolerance``. Options that set those constraint or score fields raise
        ValueError. Options whose
        ``feasibility_tolerance`` differs from both the default ``1e-6`` and the family
        ``feasibility_tolerance`` also raise ValueError. One family run decides feasibility
        with one tolerance.
    evaluation_budget : int | None, default=None
        Maximum number of processed assignments, checked before each assignment. Every processed
        assignment is retained. ``0`` returns an empty partial result. ``None`` means no limit.
    cancellation_function : callable | None
        Predicate checked between assignments. A partial result cannot be resumed.
    feasibility_tolerance : float, default=1e-6
        Absolute residual allowance of the verification. Bounds and membership have none.
    reuse_observations : bool, default=True
        Whether a cost subproblem reuses an exact observation at the same design instead of a
        new call. Within one solve, each group block is scored, and its ``constraint_function``
        residuals are computed, once per distinct value: a finite-difference step of the solver
        changes one block and repeats the others. One ``family_constraint_function`` call per
        design serves its inequalities and its equalities. The checks of the start and the
        proposal read the cost and the residuals that the solver observed at the same design;
        region membership is still checked fresh. The reuse assumes deterministic regions and
        callbacks whose values depend on the design alone. Results are then identical, and
        only the callback calls drop. Set False for fully independent checks, for a model that
        can change between calls, or for a callback that must see every request. False also
        switches off the reuse of the built-in witness search
        (``CommonDesignOptions.reuse_observations``).
    reuse_search_misses : bool, default=False
        Whether a repeated query of a group whose witness search missed returns the stored
        miss of this call without a new search. The default search is deterministic, so it
        gives the same miss again: outcomes stay identical, and the repeated searches
        disappear. A stochastic ``score_optimizer`` or caller finder loses its retries and can
        find fewer witnesses (a solution-quality tradeoff). A reused miss counts in
        ``cache_hits``, so ``common_design_evaluations`` and ``design_point_evaluations``
        fall. A miss never prunes a group and never enters ``subset_results``.
    keep_solver_output : bool, default=True
        Whether each solved candidate keeps the raw optimizer output in ``output``. False
        stores ``None`` there, so a large enumeration keeps the assignment, the design, the
        cost, and the evidence only. Results and statuses do not change.
    keep_evidence : bool, default=True
        Whether each candidate keeps its verification evidence (``SubproblemEvidence`` with
        the check records of the start and the proposal). False stores ``None``, also for
        assignments without a solve, so the rejection reasons are lost. Results do not change.

    Returns
    -------
    ExhaustiveFamilyResult
        Candidates with their verification evidence, diagnostics, ``complete``, ``stop_reason``,
        and the conclusive subset answers of the preparation. The ``stop_reason`` is
        ``"completed"`` after the full traversal and ``"cancelled"`` or
        ``"evaluation-budget"`` after a stop. ``best`` returns the lowest-cost candidate with a
        design.

    Raises
    ------
    TypeError
        A region or ``common_design`` lacks the required capability, a constraint function
        returns the wrong type, or ``evaluation_budget`` is neither an integer nor None.
    ValueError
        Regions, schemes, prepared inputs, options, residuals, or solver proposals are invalid.

    Notes
    -----
    For assignment ``(0, 1, 0)`` with region variables ``(x, y)``, the design is
    ``[x_group_0, y_group_0, x_group_1, y_group_1]``. Variants 0 and 2 share the first block;
    variant 1 uses the second. Prepared bounds and start designs use the same layout.

    A search miss proves nothing about a group, so it must not look like infeasibility: the
    assignment still receives a cost solve. The common bounds contain every admissible shared
    design, so they exclude none. This costs more solves than gating on witnesses, but an
    assignment can now return a finite verified cost although its witness search missed.
    """
    if not regions:
        raise ValueError("at least one component candidate region is required")
    if not isinstance(keep_solver_output, bool) or not isinstance(keep_evidence, bool):
        raise TypeError("keep_solver_output and keep_evidence must be booleans")
    problem = _ComponentFamilyProblem.start(
        regions,
        cost_function,
        optimizer,
        optimizer_options,
        constraint_function,
        constraint_options,
        family_constraint_function,
        family_constraint_options,
        use_variant_score,
        variant_score_policy,
        common_design,
        feasibility_tolerance,
        reuse_observations,
        reuse_search_misses,
        linear_inequalities=linear_inequalities,
        linear_equalities=linear_equalities,
    )
    problem.keep_solver_output, problem.keep_evidence = keep_solver_output, keep_evidence
    evaluation_budget = _validate_evaluation_budget(evaluation_budget, "evaluation_budget")
    if assignment_bounds is not None and assignment_schemes is None:
        raise ValueError("assignment_bounds requires explicit assignment_schemes")
    if initial_designs is not None and assignment_schemes is None:
        raise ValueError("initial_designs requires explicit assignment_schemes")
    if assignment_bounds is not None and len(assignment_bounds) != len(assignment_schemes or ()):
        raise ValueError("assignment_bounds must contain one pair per assignment scheme")
    if initial_designs is not None and len(initial_designs) != len(assignment_schemes or ()):
        raise ValueError("initial_designs must contain one design per assignment scheme")
    schemes: Iterable[AssignmentScheme] = (
        tuple(assignment_schemes)
        if assignment_schemes is not None
        else iter_assignment_schemes(len(regions))
    )
    candidates: list[FamilyOptimizationCandidate] = []
    stop_reason: FamilyStopReason = "completed"
    for index, assignment in enumerate(schemes):
        if cancellation_function is not None and cancellation_function():
            stop_reason = "cancelled"
            break
        if evaluation_budget is not None and len(candidates) >= evaluation_budget:
            stop_reason = "evaluation-budget"
            break
        optimization = problem.optimize(
            assignment,
            None if assignment_bounds is None else assignment_bounds[index],
            None if initial_designs is None else initial_designs[index],
            solve_after_search_miss=True,
        )
        candidates.append(FamilyOptimizationCandidate(assignment, optimization))
    return ExhaustiveFamilyResult(
        tuple(candidates),
        problem.search.memo.diagnostics.snapshot(),
        stop_reason == "completed",
        stop_reason,
        problem.search.memo.subset_results(),
    )


def optimize_component_product_family_metaheuristic(
    cost_function: FamilyCostFunction,
    regions: Sequence[RegionQuery],
    *,
    metaheuristic: AssignmentMetaheuristic
    | Callable[..., AssignmentMetaheuristicResult]
    | None = None,
    metaheuristic_options: AssignmentGeneticOptions | Mapping[str, object] | None = None,
    optimizer: BoundedOptimizer | Callable[..., SubproblemResult] = scipy_bounded_optimizer,
    optimizer_options: Mapping[str, object] | None = None,
    constraint_function: VariantConstraint | None = None,
    constraint_options: Mapping[str, object] | None = None,
    family_constraint_function: FamilyConstraint | None = None,
    family_constraint_options: Mapping[str, object] | None = None,
    linear_inequalities: AssignmentLinearRows | None = None,
    linear_equalities: AssignmentLinearRows | None = None,
    use_variant_score: bool = True,
    variant_score_policy: DeficitScoringPolicy | None = None,
    common_design: CommonDesignOptions | CommonDesignFinder | None = None,
    rng: np.random.Generator | int | None = None,
    feasibility_tolerance: float = DEFAULT_FEASIBILITY_TOLERANCE,
    reuse_observations: bool = True,
    reuse_search_misses: bool = False,
) -> MetaheuristicFamilyResult:
    """Search assignments with an integer metaheuristic over shared-design subproblems.

    The metaheuristic proposes group labels for variants 1 to ``n - 1``; variant 0 always has label
    zero. Each proposal is relabeled canonically, so equivalent labelings reuse one subproblem
    answer within the call. The objective of a proposal is the verified cost of its continuous
    subproblem, as in :func:`optimize_component_product_family_exhaustive`. A group without a
    common-design witness gives the proposal positive infinity without a cost solve. A later
    proposal of the same assignment searches again, unless ``reuse_search_misses`` is set.
    Finally, the selected assignment is solved (or read from this call's memo) and returned,
    with ``final_status``, the outcome of that selected assignment.

    A family without product variants (``regions=[]``) has nothing to search. The function
    then checks every input that needs no region and returns the empty-family result: the
    empty assignment, no design (cost ``+inf``, evidence reason ``"empty-family"``), no outer
    output, zero counters, and ``final_status="empty-family"``. No callback runs: not the
    cost, the metaheuristic, the constraints, or the finder.

    Without ``metaheuristic``, the built-in genetic algorithm runs with its default options of
    ten candidates and one hundred generations. A metaheuristic finds useful assignments within
    finite work; it does not certify the best assignment.

    Parameters
    ----------
    cost_function : FamilyCostFunction
        ``cost_function(design, assignment)`` returns the scalar family cost. ``design`` holds one
        region-width block per canonical group, in group-label order.
    regions : Sequence[RegionQuery]
        One region per product variant, with one shared variable order and width. An empty
        sequence gives the empty-family result.
    metaheuristic : AssignmentMetaheuristic | Callable[..., AssignmentMetaheuristicResult] | None
        ``metaheuristic(objective, lower_bounds, upper_bounds, **options)``. For ``n`` variants the
        integer bounds have ``n - 1`` entries: zeros and ``[1, 2, ..., n - 1]``. The objective and
        the returned ``assignment_values`` accept these reduced labels, which must respect the
        bounds, or a full vector of ``n`` nonnegative labels. Both are relabeled by first
        appearance: reduced ``[0, 2]`` becomes full ``[0, 0, 2]``, then canonical ``(0, 0, 1)``.
        ``None`` selects :func:`genetic_assignment_metaheuristic`.
    metaheuristic_options : AssignmentGeneticOptions | Mapping[str, object] | None
        Options of the built-in genetic algorithm, or keyword arguments of a supplied metaheuristic.
    optimizer : BoundedOptimizer | Callable[..., SubproblemResult]
        Continuous optimizer of the family cost; default SciPy SLSQP.
    optimizer_options : Mapping[str, object] | None
        Keyword arguments of ``optimizer``.
    constraint_function : VariantConstraint | None
        Inequality residual array for one group block. A tuple raises ``TypeError``.
    constraint_options : Mapping[str, object] | None
        Keyword arguments of ``constraint_function``.
    family_constraint_function : FamilyConstraint | None, default=None
        Constraint of the complete packed design, as in
        :func:`optimize_component_product_family_exhaustive`.
    family_constraint_options : Mapping[str, object] | None, default=None
        Keyword arguments of ``family_constraint_function``.
    linear_inequalities, linear_equalities : Mapping[AssignmentScheme, tuple] | None
        Linear rows of the packed design of each canonical assignment, as in
        :func:`optimize_component_product_family_exhaustive`. They serve every assignment that
        the metaheuristic proposes. Default ``None``.
    use_variant_score : bool, default=True
        Whether region scores use the variant-score transform. Membership is checked regardless.
    variant_score_policy : DeficitScoringPolicy | None, default=None
        Weights and rules of the variant score (see :func:`component_cumulative_score`), for the
        group coverage columns and the built-in common-design search. ``deficit_weight`` is a
        scalar or one weight per product variant; each group column and each subset search uses
        the weights of its members, in member order. Membership alone decides feasibility, so the
        policy changes the solver guidance, witnesses, and starts, never a feasibility decision.
        ``None`` uses unit weights and the default rules. It requires ``use_variant_score=True``.
        A custom scorer runs once per scored batch; the observation reuse assumes that it is
        deterministic.
    common_design : CommonDesignOptions | CommonDesignFinder | None
        Witness search, as in :func:`optimize_component_product_family_exhaustive`. Options that
        set the constraint fields, ``use_variant_score=False``, a ``variant_score_policy``, or a
        ``feasibility_tolerance`` other than the default and the family value raise ValueError.
    rng : numpy.random.Generator | int | None
        Generator of the genetic algorithm. ``None`` creates an unseeded generator. An integer
        seed creates a new generator through ``numpy.random.default_rng``.
    feasibility_tolerance : float, default=1e-6
        Absolute residual allowance of the verification. Bounds and membership have none.
    reuse_observations : bool, default=True
        Whether a cost subproblem reuses an exact observation at the same design, as in
        :func:`optimize_component_product_family_exhaustive`. The reuse assumes deterministic
        regions and callbacks. Set False for a model that can change between calls.
    reuse_search_misses : bool, default=False
        Whether a later proposal that contains a group whose witness search missed reuses the
        stored miss of this call instead of a new search, as in
        :func:`optimize_component_product_family_exhaustive`. The proposal still costs
        infinity. A stochastic ``score_optimizer`` or caller finder loses its retries.

    Returns
    -------
    MetaheuristicFamilyResult
        Selected assignment and its verified design, metaheuristic output, diagnostics, the
        conclusive assignment and subset answers of this call, and ``final_status``:
        ``"feasible"`` when the selected assignment has a verified design,
        ``"certified-infeasible"`` when the memo of the call stores it without a design (a
        group is certified infeasible), ``"search-miss"`` otherwise, and ``"empty-family"``
        for ``regions=[]``. ``diagnostics.elapsed_seconds`` stays ``None``.

    Raises
    ------
    TypeError
        A region, ``common_design``, or the metaheuristic has the wrong capability, result type, or
        options type.
    ValueError
        Regions, options, labels, residuals, or solver proposals are invalid.
    """
    generator = np.random.default_rng(rng)
    if not regions:
        # Check every input that needs no region; the empty family runs no callback.
        _family_subset_search(
            regions,
            constraint_function,
            constraint_options,
            use_variant_score,
            variant_score_policy,
            common_design,
            feasibility_tolerance,
            reuse_observations,
            reuse_search_misses,
        )
        # Without variants every key except the empty assignment is malformed; no solve follows,
        # so the column count is not checked.
        _assignment_linear_rows(
            linear_inequalities, "linear_inequalities", variant_count=0, width=None
        )
        _assignment_linear_rows(linear_equalities, "linear_equalities", variant_count=0, width=None)
        _genetic_options(metaheuristic, metaheuristic_options)
        return _empty_family_result()
    problem = _ComponentFamilyProblem.start(
        regions,
        cost_function,
        optimizer,
        optimizer_options,
        constraint_function,
        constraint_options,
        family_constraint_function,
        family_constraint_options,
        use_variant_score,
        variant_score_policy,
        common_design,
        feasibility_tolerance,
        reuse_observations,
        reuse_search_misses,
        linear_inequalities=linear_inequalities,
        linear_equalities=linear_equalities,
    )
    return _metaheuristic_run(problem, metaheuristic, metaheuristic_options, generator)


def optimize_component_product_family_metaheuristic_runs(
    cost_function: FamilyCostFunction,
    regions: Sequence[RegionQuery],
    *,
    rngs: Sequence[np.random.Generator | int | None],
    share_solved_assignments: bool = False,
    metaheuristic: AssignmentMetaheuristic
    | Callable[..., AssignmentMetaheuristicResult]
    | None = None,
    metaheuristic_options: AssignmentGeneticOptions | Mapping[str, object] | None = None,
    optimizer: BoundedOptimizer | Callable[..., SubproblemResult] = scipy_bounded_optimizer,
    optimizer_options: Mapping[str, object] | None = None,
    constraint_function: VariantConstraint | None = None,
    constraint_options: Mapping[str, object] | None = None,
    family_constraint_function: FamilyConstraint | None = None,
    family_constraint_options: Mapping[str, object] | None = None,
    linear_inequalities: AssignmentLinearRows | None = None,
    linear_equalities: AssignmentLinearRows | None = None,
    use_variant_score: bool = True,
    variant_score_policy: DeficitScoringPolicy | None = None,
    common_design: CommonDesignOptions | CommonDesignFinder | None = None,
    feasibility_tolerance: float = DEFAULT_FEASIBILITY_TOLERANCE,
    reuse_observations: bool = True,
    reuse_search_misses: bool = False,
    run_started: Callable[[int], None] | None = None,
) -> tuple[MetaheuristicFamilyResult, ...]:
    """Repeat the metaheuristic search of one component family, one run per generator.

    The function runs one search of :func:`optimize_component_product_family_metaheuristic`
    per generator in ``rngs``, in order, on the calling thread. Each run has its own
    generator, its own common-design memo, its own diagnostics, and its own result. By
    default, each run equals a separate call with its generator. With
    ``share_solved_assignments``, one store of solved assignments, created by this call,
    serves every run: a run that requests an assignment that an earlier run solved reads the
    stored answer instead of a new cost solve. Repeated runs show how reproducible a random
    search is, and the store removes the repeated cost solves of such a study.

    Parameters
    ----------
    cost_function : FamilyCostFunction
        ``cost_function(design, assignment)`` returns the scalar family cost, as in
        :func:`optimize_component_product_family_metaheuristic`.
    regions : Sequence[RegionQuery]
        One region per product variant, with one shared variable order and width. An empty
        sequence gives one empty-family result per run, as
        :func:`optimize_component_product_family_metaheuristic` does, without any model
        callback; ``run_started`` is still called once per run.
    rngs : Sequence[numpy.random.Generator | int | None]
        Generator of each run, in run order; the number of entries is the number of runs.
        Each entry is converted once with ``numpy.random.default_rng``. An empty sequence
        validates the inputs, the outer-search options included, calls no callback, and
        returns an empty tuple.
    share_solved_assignments : bool, default=False
        Whether the runs share their solved assignments (see Notes). The genetic decisions,
        the selected assignments, the designs, and the costs stay the same for deterministic
        callbacks, optimizer, and witness search. Tradeoff: the run times and the work
        counters of the later runs then no longer describe independent runs, so the default
        is off.
    metaheuristic : AssignmentMetaheuristic | Callable[..., AssignmentMetaheuristicResult] | None
        Outer search of every run, as in
        :func:`optimize_component_product_family_metaheuristic`.
    metaheuristic_options : AssignmentGeneticOptions | Mapping[str, object] | None
        Options of the built-in genetic algorithm, or keyword arguments of ``metaheuristic``.
    optimizer : BoundedOptimizer | Callable[..., SubproblemResult]
        Continuous optimizer of the family cost; default SciPy SLSQP. With
        ``share_solved_assignments``, it must be deterministic (see Notes).
    optimizer_options : Mapping[str, object] | None
        Keyword arguments of ``optimizer``.
    constraint_function : VariantConstraint | None
        Inequality residual array for one group block. A tuple raises ``TypeError``.
    constraint_options : Mapping[str, object] | None
        Keyword arguments of ``constraint_function``.
    family_constraint_function : FamilyConstraint | None, default=None
        Constraint of the complete packed design, as in
        :func:`optimize_component_product_family_exhaustive`.
    family_constraint_options : Mapping[str, object] | None, default=None
        Keyword arguments of ``family_constraint_function``.
    linear_inequalities, linear_equalities : Mapping[AssignmentScheme, tuple] | None
        Linear rows of the packed design of each canonical assignment, as in
        :func:`optimize_component_product_family_exhaustive`. They serve every assignment that
        the metaheuristic proposes. Default ``None``.
    use_variant_score : bool, default=True
        Whether region scores use the variant-score transform. Membership is checked regardless.
    variant_score_policy : DeficitScoringPolicy | None, default=None
        Weights and rules of the variant score (see :func:`component_cumulative_score`), for the
        group coverage columns and the built-in common-design search. ``deficit_weight`` is a
        scalar or one weight per product variant; each group column and each subset search uses
        the weights of its members, in member order. Membership alone decides feasibility, so the
        policy changes the solver guidance, witnesses, and starts, never a feasibility decision.
        ``None`` uses unit weights and the default rules. It requires ``use_variant_score=True``.
        A custom scorer runs once per scored batch; the observation reuse assumes that it is
        deterministic.
    common_design : CommonDesignOptions | CommonDesignFinder | None
        Witness search of every run, as in
        :func:`optimize_component_product_family_metaheuristic`. With
        ``share_solved_assignments``, a caller finder must be deterministic (see Notes).
    feasibility_tolerance : float, default=1e-6
        Absolute residual allowance of the verification. Bounds and membership have none.
    reuse_observations : bool, default=True
        Whether a cost subproblem reuses an exact observation at the same design, as in
        :func:`optimize_component_product_family_exhaustive`.
    reuse_search_misses : bool, default=False
        Whether a later proposal of a run reuses a stored miss of the same run, as in
        :func:`optimize_component_product_family_metaheuristic`. A search miss is not a
        conclusive answer, so it never enters the store of solved assignments.
    run_started : Callable[[int], None] | None, default=None
        Function called with the zero-based run index before each run starts, so a caller
        can report each run as it occurs. ``None`` reports nothing.

    Returns
    -------
    tuple[MetaheuristicFamilyResult, ...]
        One result per generator, in run order, each with its ``final_status``.
        ``diagnostics.elapsed_seconds`` of each run holds its wall-clock time in seconds, from
        the start of its search to its selected assignment.

    Raises
    ------
    TypeError
        If ``share_solved_assignments`` is not a Boolean, or as
        :func:`optimize_component_product_family_metaheuristic`.
    ValueError
        As :func:`optimize_component_product_family_metaheuristic`.

    Notes
    -----
    The store holds conclusive answers only: verified results with a design and results of a
    certified-infeasible group. A stored answer counts as one cache hit and no assignment
    evaluation of the run that reads it. The memo of that run also stores it, so its
    ``assignment_results`` lists every conclusive assignment that it requested, and the
    finite-cost assignments of a run keep their count.

    The solve of one assignment depends only on the regions, the cost, the constraints, the
    optimizer and its options, the witness search, and the tolerance, and these are fixed
    during the call. The store lives only during the call, so no caller can pass it with other
    inputs. For deterministic callbacks, optimizer, and witness search, a new solve gives the
    stored design and cost again. The defaults (SLSQP and :func:`find_common_design`) are
    deterministic. The genetic search reads only these costs and its own generator, and a cost
    solve draws nothing from that generator. A stored answer therefore changes no draw and no
    cost: the genetic decisions, the selected assignments, the designs, and the costs are those
    of separate calls with the same generators. Reusing a completed solve for the same input
    key is memoization. An optimizer or finder that draws random numbers, or a model that
    changes between calls, breaks this equality; keep the store off for them.

    Cancellation is external control state, so the equality does not cover a run that receives
    a cancellation request. The ``cancellation`` predicate of a :class:`CommonDesignOptions`
    record is checked before each read of a stored answer. When it returns True, the request
    reads no stored answer and continues as in an independent run: each group search that the
    memo of the run does not hold returns its cancelled search miss. A run that read stored
    answers before the request searched fewer groups itself, so it can then report a search
    miss for an assignment that a separate call would still solve from its memo. A caller
    finder that stops on its own cancellation is not deterministic; keep the store off for it.

    Tradeoff: the work records of later runs show fewer assignment evaluations, more cache
    hits, fewer common-design searches and ``subset_results``, and a smaller
    ``elapsed_seconds``, so the run times no longer describe independent runs. A run that reads
    stored answers also searches fewer groups, so its memo can lack a certified-infeasible
    group that a separate call would hold. A larger group that contains it is then searched
    instead of pruned. If that search ends as a search miss, the assignment is missing from
    ``assignment_results`` instead of listed as certified infeasible. Its cost is positive
    infinity in both cases, so the genetic decisions do not change.
    """
    if not isinstance(share_solved_assignments, bool):
        raise TypeError("share_solved_assignments must be a boolean")
    generators = [np.random.default_rng(rng) for rng in rngs]
    if not regions:
        # Check every input that needs no region; the empty family runs no model callback.
        _family_subset_search(
            regions,
            constraint_function,
            constraint_options,
            use_variant_score,
            variant_score_policy,
            common_design,
            feasibility_tolerance,
            reuse_observations,
            reuse_search_misses,
        )
        # Without variants every key except the empty assignment is malformed; no solve follows,
        # so the column count is not checked.
        _assignment_linear_rows(
            linear_inequalities, "linear_inequalities", variant_count=0, width=None
        )
        _assignment_linear_rows(linear_equalities, "linear_equalities", variant_count=0, width=None)
        _genetic_options(metaheuristic, metaheuristic_options)
        empty_results: list[MetaheuristicFamilyResult] = []
        for run in range(len(generators)):
            if run_started is not None:
                run_started(run)
            # As for a nonempty run, the run time starts after the progress callback.
            empty_results.append(_empty_family_result(started=perf_counter()))
        return tuple(empty_results)
    shared: dict[PatternKey, SubproblemResult] | None = {} if share_solved_assignments else None

    def start_run() -> _ComponentFamilyProblem:
        """Return a new problem of one run with an empty memo.

        No call-time inputs.

        Returns
        -------
        _ComponentFamilyProblem
            Problem of the enclosing inputs. With sharing, its requests read, and its solved
            assignments join, the store ``shared`` of this call.
        """
        problem = _ComponentFamilyProblem.start(
            regions,
            cost_function,
            optimizer,
            optimizer_options,
            constraint_function,
            constraint_options,
            family_constraint_function,
            family_constraint_options,
            use_variant_score,
            variant_score_policy,
            common_design,
            feasibility_tolerance,
            reuse_observations,
            reuse_search_misses,
            linear_inequalities=linear_inequalities,
            linear_equalities=linear_equalities,
        )
        problem.shared_subproblems = shared
        return problem

    if not generators:
        # Validate the inputs as a run does, without a callback call; no run follows.
        start_run()
        _genetic_options(metaheuristic, metaheuristic_options)
        return ()
    results: list[MetaheuristicFamilyResult] = []
    for run, generator in enumerate(generators):
        problem = start_run()
        if run_started is not None:
            run_started(run)
        results.append(
            _metaheuristic_run(
                problem,
                metaheuristic,
                metaheuristic_options,
                generator,
                started=perf_counter(),
            )
        )
    return tuple(results)


def _genetic_options(
    metaheuristic: AssignmentMetaheuristic | Callable[..., AssignmentMetaheuristicResult] | None,
    metaheuristic_options: AssignmentGeneticOptions | Mapping[str, object] | None,
) -> AssignmentGeneticOptions | None:
    """Resolve and validate the options of the outer search before any search starts.

    Parameters
    ----------
    metaheuristic : AssignmentMetaheuristic | Callable[..., AssignmentMetaheuristicResult] | None
        Outer search, or ``None`` for :func:`genetic_assignment_metaheuristic`.
    metaheuristic_options : AssignmentGeneticOptions | Mapping[str, object] | None
        Options of the built-in genetic algorithm, or keyword arguments of ``metaheuristic``.

    Returns
    -------
    AssignmentGeneticOptions | None
        Validated options of the built-in genetic algorithm when ``metaheuristic`` is ``None``.
        ``None`` for a supplied metaheuristic, which receives ``metaheuristic_options`` as
        keyword arguments.

    Raises
    ------
    TypeError
        If typed genetic options go to a supplied metaheuristic, or a mapping names an unknown
        genetic option.
    ValueError
        If a built-in genetic option is invalid.
    """
    if metaheuristic is not None:
        if isinstance(metaheuristic_options, AssignmentGeneticOptions):
            raise TypeError(
                "typed AssignmentGeneticOptions apply only to the default metaheuristic"
            )
        return None
    if metaheuristic_options is None:
        return AssignmentGeneticOptions()
    if isinstance(metaheuristic_options, AssignmentGeneticOptions):
        return metaheuristic_options
    return AssignmentGeneticOptions(**cast(Any, dict(metaheuristic_options)))


def _metaheuristic_run(
    problem: _ComponentFamilyProblem,
    metaheuristic: AssignmentMetaheuristic | Callable[..., AssignmentMetaheuristicResult] | None,
    metaheuristic_options: AssignmentGeneticOptions | Mapping[str, object] | None,
    generator: np.random.Generator,
    *,
    started: float | None = None,
) -> MetaheuristicFamilyResult:
    """Run one metaheuristic search of a prepared problem and solve its selected assignment.

    Parameters
    ----------
    problem : _ComponentFamilyProblem
        Prepared problem with its memo; its regions fix the number of variants.
    metaheuristic : AssignmentMetaheuristic | Callable[..., AssignmentMetaheuristicResult] | None
        Outer search, or ``None`` for :func:`genetic_assignment_metaheuristic`.
    metaheuristic_options : AssignmentGeneticOptions | Mapping[str, object] | None
        Options of the built-in genetic algorithm, or keyword arguments of ``metaheuristic``.
    generator : numpy.random.Generator
        Generator of the built-in genetic algorithm.
    started : float | None, default=None, keyword-only
        ``time.perf_counter`` value at the start of the run. With a value, the diagnostics
        record the elapsed seconds; ``None`` leaves ``elapsed_seconds`` unset.

    Returns
    -------
    MetaheuristicFamilyResult
        Selected assignment, its verified design, the outer output, and the memo records.

    Raises
    ------
    TypeError
        If typed genetic options go to a supplied metaheuristic, or the metaheuristic returns
        the wrong type.
    ValueError
        If labels, residuals, or solver proposals are invalid.
    """
    number_variants = len(problem.search.regions)
    lower = np.zeros(number_variants - 1, dtype=np.int64)
    upper = np.arange(1, number_variants, dtype=np.int64)

    def objective(values: NDArray[np.int64]) -> float:
        """Return the verified subproblem cost of one reduced or full label vector.

        Parameters
        ----------
        values : ndarray of int64
            Reduced or full group-label vector within the enclosing label bounds.

        Returns
        -------
        float
            Cost of the verified subproblem for the decoded assignment. The callback reuses
            the assignment problem's evaluation and cache contract. It does not turn a failed
            subproblem into a feasible design.
        """
        return problem.optimize(_assignment_from_labels(values, number_variants, lower, upper)).cost

    genetic_options = _genetic_options(metaheuristic, metaheuristic_options)
    if genetic_options is not None:
        outer_result = genetic_assignment_metaheuristic(
            objective, lower.copy(), upper.copy(), options=genetic_options, rng=generator
        )
    else:
        configurable_metaheuristic = cast(Callable[..., object], metaheuristic)
        # _genetic_options rejected typed genetic options for a supplied metaheuristic.
        keywords = cast(Mapping[str, object] | None, metaheuristic_options)
        raw_outer_result = configurable_metaheuristic(
            objective, lower.copy(), upper.copy(), **dict(keywords or {})
        )
        if not isinstance(raw_outer_result, AssignmentMetaheuristicResult):
            raise TypeError("metaheuristic must return AssignmentMetaheuristicResult")
        outer_result = raw_outer_result
    assignment = _assignment_from_labels(
        outer_result.assignment_values, number_variants, lower, upper
    )
    selected = problem.optimize(assignment)
    memo = problem.search.memo
    if started is not None:
        memo.diagnostics.elapsed_seconds = perf_counter() - started
    # The memo stores conclusive answers only: a design, or a certified-infeasible group. A
    # selected assignment without a design that the memo does not hold is a search miss.
    stored = memo.subproblems.get(assignment.groups)
    final_status: FamilyFinalStatus
    if selected.design is not None:
        final_status = "feasible"
    elif stored is not None and stored.design is None:
        final_status = "certified-infeasible"
    else:
        final_status = "search-miss"
    return MetaheuristicFamilyResult(
        FamilyOptimizationCandidate(assignment, selected),
        outer_result.output,
        memo.diagnostics.snapshot(),
        memo.assignment_results(),
        memo.subset_results(),
        final_status=final_status,
    )


def _empty_family_result(*, started: float | None = None) -> MetaheuristicFamilyResult:
    """Return the metaheuristic result of a family without product variants.

    Parameters
    ----------
    started : float | None, default=None, keyword-only
        ``time.perf_counter`` value at the start of the run. With a value, the diagnostics
        record the elapsed seconds; ``None`` leaves ``elapsed_seconds`` unset.

    Returns
    -------
    MetaheuristicFamilyResult
        The empty assignment without a design (cost ``+inf``, evidence reason
        ``"empty-family"``), no outer output, a read-only snapshot of zero counters, no
        assignment or subset answers, and ``final_status="empty-family"``.
    """
    diagnostics = SearchDiagnostics()
    if started is not None:
        diagnostics.elapsed_seconds = perf_counter() - started
    return MetaheuristicFamilyResult(
        FamilyOptimizationCandidate(
            AssignmentScheme(()),
            SubproblemResult(
                None, np.inf, evidence=SubproblemEvidence("none", reason="empty-family")
            ),
        ),
        None,
        diagnostics.snapshot(),
        (),
        (),
        final_status="empty-family",
    )


def _family_subset_search(
    regions: Sequence[RegionQuery],
    constraint_function: VariantConstraint | None,
    constraint_options: Mapping[str, object] | None,
    use_variant_score: bool,
    variant_score_policy: DeficitScoringPolicy | None,
    common_design: CommonDesignOptions | CommonDesignFinder | None,
    feasibility_tolerance: float,
    reuse_observations: bool,
    reuse_search_misses: bool,
) -> tuple[_SubsetSearch, float, bool, DeficitScoringPolicy | None]:
    """Check the region-free settings of a family call and start its witness search.

    The function gives the built-in witness search the family constraints, score, and
    tolerance. A caller-supplied finder is used as given. The built-in search reuses
    observations only when both ``reuse_observations`` and its own option allow it. Options that
    set their own constraint function, constraint options, ``use_variant_score=False``, or a
    ``variant_score_policy`` raise ValueError, because the family operation defines these for the
    witness search and for final verification alike. Options whose ``feasibility_tolerance``
    differs from both the default ``1e-6`` and the family ``feasibility_tolerance`` raise
    ValueError for the same reason. The default value counts as unset, because a dataclass field
    cannot record whether the caller set it. Options that set ``linear_inequalities`` or
    ``linear_equalities`` raise ValueError too: the family cost searches take their linear rows
    per sharing assignment. Rows in the witness search alone would make a certified-infeasible
    group refer to requirements that the cost check does not apply to the returned design, so
    one family has one set of linear requirements.

    The witness search supplies the starts, gates the metaheuristic assignments (a group without a
    witness costs infinity without a cost solve), and reports subset results as feasible. A second
    tolerance there would give "feasible" two meanings in one result.

    Every check here needs no region, so an empty family validates its settings with this
    function too. No region classification and no callback runs.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        Candidate regions, one per product variant, with one shared dimension; can be empty.
    constraint_function : VariantConstraint | None
        Inequality constraint of one group design, or ``None``.
    constraint_options : Mapping[str, object] | None
        Keywords passed to ``constraint_function``.
    use_variant_score : bool
        Aggregation rule of the region scores; see :func:`component_cumulative_score`.
    variant_score_policy : DeficitScoringPolicy | None
        Weights and rules of the variant score, with a scalar weight or one weight per product
        variant, or ``None``.
    common_design : CommonDesignOptions | CommonDesignFinder | None
        Witness-search settings, a caller finder, or ``None`` for the defaults.
    feasibility_tolerance : float
        Absolute residual allowance of the verification.
    reuse_observations : bool
        Whether the cost subproblems reuse exact observations; see
        :func:`optimize_component_product_family_exhaustive`.
    reuse_search_misses : bool
        Whether repeated queries of a missed group reuse the stored miss.

    Returns
    -------
    tuple[_SubsetSearch, float, bool, DeficitScoringPolicy | None]
        Witness search with an empty memo, the validated tolerance, the validated observation
        reuse flag, and the validated policy.

    Raises
    ------
    ValueError
        If the witness-search options set their own constraints, variant-score rule, policy,
        linear rows, or a tolerance that conflicts with the family tolerance. If the tolerance
        is invalid, the policy comes with ``use_variant_score=False`` or with a custom score
        function of the options, or its weight width is neither one nor the variant count. If
        the region dimensions differ.
    TypeError
        If ``common_design`` has an unsupported form, a region is invalid, the policy has the
        wrong type, or a flag is not a Boolean.
    """
    tolerance = _validate_feasibility_tolerance(feasibility_tolerance)
    reuse = _validate_reuse_observations(reuse_observations)
    policy = _validate_variant_score_policy(variant_score_policy, use_variant_score)
    _check_variant_weight_width(policy, len(regions))
    if common_design is None or isinstance(common_design, CommonDesignOptions):
        settings = CommonDesignOptions() if common_design is None else common_design
        if (
            settings.constraint_function is not None
            or settings.constraint_options is not None
            or not settings.use_variant_score
            or settings.variant_score_policy is not None
        ):
            raise ValueError(
                "set constraint_function, constraint_options, use_variant_score, and "
                "variant_score_policy on the family optimization; its common-design search "
                "inherits them"
            )
        if settings.feasibility_tolerance not in (DEFAULT_FEASIBILITY_TOLERANCE, tolerance):
            raise ValueError(
                "set feasibility_tolerance on the family optimization; its common-design "
                "search inherits it"
            )
        if settings.linear_inequalities is not None or settings.linear_equalities is not None:
            raise ValueError(
                "set linear rows per assignment on the family optimization "
                "(linear_inequalities, linear_equalities); its common-design search takes none"
            )
        common_design = replace(
            settings,
            use_variant_score=use_variant_score,
            variant_score_policy=policy,
            constraint_function=constraint_function,
            constraint_options=constraint_options,
            feasibility_tolerance=tolerance,
            reuse_observations=settings.reuse_observations and reuse,
        )
    search = _SubsetSearch.start(regions, common_design, reuse_search_misses=reuse_search_misses)
    return search, tolerance, reuse, policy


@dataclass(slots=True)
class _ComponentFamilyProblem:
    """One component-family problem: regions, cost, solver, constraints, and the call's memo.

    ``optimize`` solves the shared-design subproblem of one assignment. The memo of
    :attr:`search` lives for one call (or one run), so nothing is reused across calls.
    :attr:`shared_subproblems` is the one exception: the runs of one call of
    :func:`optimize_component_product_family_metaheuristic_runs` share their solved
    assignments through it. That store, too, lives only during its call.

    :attr:`linear_inequalities` and :attr:`linear_equalities` hold the validated linear rows of
    the packed design per canonical assignment, or ``None``. The rows are a function of the
    canonical assignment, so the memo and the shared store stay correct.
    """

    search: _SubsetSearch
    cost_function: FamilyCostFunction
    optimizer: BoundedOptimizer | Callable[..., SubproblemResult]
    optimizer_options: Mapping[str, object] | None
    constraint_function: VariantConstraint | None
    constraint_options: Mapping[str, object] | None
    family_constraint_function: FamilyConstraint | None
    family_constraint_options: Mapping[str, object] | None
    use_variant_score: bool
    variant_score_policy: DeficitScoringPolicy | None
    feasibility_tolerance: float
    dimension: int
    reuse_observations: bool
    keep_solver_output: bool = True
    keep_evidence: bool = True
    shared_subproblems: dict[PatternKey, SubproblemResult] | None = None
    linear_inequalities: dict[AssignmentScheme, LinearRows] | None = None
    linear_equalities: dict[AssignmentScheme, LinearRows] | None = None

    @classmethod
    def start(
        cls,
        regions: Sequence[RegionQuery],
        cost_function: FamilyCostFunction,
        optimizer: BoundedOptimizer | Callable[..., SubproblemResult],
        optimizer_options: Mapping[str, object] | None,
        constraint_function: VariantConstraint | None,
        constraint_options: Mapping[str, object] | None,
        family_constraint_function: FamilyConstraint | None,
        family_constraint_options: Mapping[str, object] | None,
        use_variant_score: bool,
        variant_score_policy: DeficitScoringPolicy | None,
        common_design: CommonDesignOptions | CommonDesignFinder | None,
        feasibility_tolerance: float,
        reuse_observations: bool,
        reuse_search_misses: bool,
        *,
        linear_inequalities: AssignmentLinearRows | None = None,
        linear_equalities: AssignmentLinearRows | None = None,
    ) -> _ComponentFamilyProblem:
        """Check the settings of a nonempty family and prepare its problem.

        :func:`_family_subset_search` checks the region-free settings and starts the witness
        search; this method adds the cost, the optimizer, the region dimension, and the linear
        rows per assignment. Every check runs before any solve or callback.

        Parameters
        ----------
        regions : Sequence[RegionQuery]
            Candidate regions, at least one, one per product variant, with one shared dimension.
        cost_function : FamilyCostFunction
            Family cost of a concatenated group design and its assignment.
        optimizer : BoundedOptimizer | callable
            Bounded optimizer of one assignment subproblem.
        optimizer_options : Mapping[str, object] | None
            Keywords passed to ``optimizer``.
        constraint_function : VariantConstraint | None
            Inequality constraint of one group design, or ``None``.
        constraint_options : Mapping[str, object] | None
            Keywords passed to ``constraint_function``.
        family_constraint_function : FamilyConstraint | None
            Constraint of the complete packed design and its assignment, or ``None``.
        family_constraint_options : Mapping[str, object] | None
            Keywords passed to ``family_constraint_function``.
        use_variant_score : bool
            Aggregation rule of the region scores; see :func:`component_cumulative_score`.
        variant_score_policy : DeficitScoringPolicy | None
            Weights and rules of the variant score, or ``None``.
        common_design : CommonDesignOptions | CommonDesignFinder | None
            Witness-search settings, a caller finder, or ``None`` for the defaults.
        feasibility_tolerance : float
            Absolute residual allowance of the verification.
        reuse_observations : bool
            Whether the cost subproblems reuse exact observations; see
            :func:`optimize_component_product_family_exhaustive`.
        reuse_search_misses : bool
            Whether repeated queries of a missed group reuse the stored miss.
        linear_inequalities, linear_equalities : Mapping[AssignmentScheme, tuple] | None
            Linear rows of the packed design per canonical assignment, or ``None``; see
            :func:`optimize_component_product_family_exhaustive`.

        Returns
        -------
        _ComponentFamilyProblem
            Problem with its search state and an empty memo.

        Raises
        ------
        ValueError
            As :func:`_family_subset_search`. Also if a linear-row key has another width than
            the variant count, a pair is malformed, or a matrix has another column count than
            the packed design of its assignment.
        TypeError
            As :func:`_family_subset_search`. Also if a linear-row value is not a mapping with
            ``AssignmentScheme`` keys.
        """
        search, tolerance, reuse, policy = _family_subset_search(
            regions,
            constraint_function,
            constraint_options,
            use_variant_score,
            variant_score_policy,
            common_design,
            feasibility_tolerance,
            reuse_observations,
            reuse_search_misses,
        )
        dimension = regions[0].bounds.dimension
        inequalities = _assignment_linear_rows(
            linear_inequalities,
            "linear_inequalities",
            variant_count=len(regions),
            width=dimension,
        )
        equalities = _assignment_linear_rows(
            linear_equalities, "linear_equalities", variant_count=len(regions), width=dimension
        )
        return cls(
            search,
            cost_function,
            optimizer,
            optimizer_options,
            constraint_function,
            constraint_options,
            family_constraint_function,
            family_constraint_options,
            use_variant_score,
            policy,
            tolerance,
            dimension,
            reuse,
            linear_inequalities=inequalities,
            linear_equalities=equalities,
        )

    def optimize(
        self,
        assignment: AssignmentScheme,
        prepared_bounds: tuple[ArrayLike, ArrayLike] | None = None,
        prepared_initial: ArrayLike | None = None,
        *,
        solve_after_search_miss: bool = False,
    ) -> SubproblemResult:
        """Return the verified shared-design optimum of one assignment.

        Group ``g`` owns entries ``g * dimension`` through ``(g + 1) * dimension - 1`` of the
        design. A result stored earlier in this call for the same canonical assignment is
        reused. Only results with a design, and certified-infeasible groups, are stored; a
        search miss can be retried. With :attr:`shared_subproblems`, a result that an earlier
        run of the same call stored there is reused next. It counts as one cache hit, and the
        memo of this run stores it, so ``assignment_results`` lists every conclusive
        assignment that this run requested. The ``cancellation`` predicate of the witness-search
        options is checked before that read. When it returns True, the request does not read the
        store and continues as in an independent run.

        Parameters
        ----------
        assignment : AssignmentScheme
            Grouping of the product variants; its width equals the number of regions.
        prepared_bounds : tuple[ArrayLike, ArrayLike] | None, optional
            Caller lower and upper bounds of the concatenated design. ``None`` uses the common
            bounds of each group.
        prepared_initial : ArrayLike | None, optional
            Start design inside the bounds. ``None`` uses the group witnesses (or the bound
            midpoint of a group without one), or the bound midpoint with prepared bounds.
        solve_after_search_miss : bool, default=False, keyword-only
            Whether a group whose witness search missed still receives a cost solve, starting
            from the midpoint of its common bounds. The exhaustive route sets it. The
            metaheuristic keeps the rule that a failed group search costs infinity.

        Returns
        -------
        SubproblemResult
            Verified design and its finite cost with the verification evidence. The result has
            ``design=None`` and ``cost=inf`` when a group is certified infeasible, a search miss
            ends the preparation, or no checked point passes.

        Raises
        ------
        ValueError
            The assignment width, prepared vectors, start design, or solver proposal is invalid.
        """
        search = self.search
        regions = search.regions
        if len(assignment.groups) != len(regions):
            raise ValueError("assignment width must match the number of product variants")
        memo = search.memo
        stored = memo.get_subproblem(assignment)
        if stored is not None:
            return stored
        shared = self.shared_subproblems
        cancellation = None if search.options is None else search.options.cancellation
        if (
            shared is not None
            and assignment.groups in shared
            and not (cancellation is not None and cancellation())
        ):
            # An earlier run of this call solved the same problem for this assignment. After a
            # cancellation request, the request takes the path of an independent run instead, so
            # a group search that this run has not stored returns its cancelled search miss.
            memo.diagnostics.cache_hits += 1
            memo.store_subproblem(assignment, shared[assignment.groups])
            return shared[assignment.groups]
        memo.diagnostics.assignment_evaluations += 1
        if prepared_bounds is None:
            lower_parts: list[FloatArray] = []
            upper_parts: list[FloatArray] = []
            initial_parts: list[FloatArray] = []
            for members in assignment.memberships:
                common = search.evaluate(members)
                bounds = search.group_bounds(members)
                if common.certified_infeasible or bounds is None:
                    result = _retained(
                        CERTIFIED_INFEASIBLE_GROUP_RESULT,
                        keep_solver_output=self.keep_solver_output,
                        keep_evidence=self.keep_evidence,
                    )
                    self._store(assignment, result)
                    return result
                if common.design is None or not common.feasible:
                    if not solve_after_search_miss:
                        return SubproblemResult(
                            None,
                            np.inf,
                            evidence=SubproblemEvidence("none", reason="search-miss-group"),
                        )
                    initial_parts.append((bounds[0] + bounds[1]) / 2.0)
                else:
                    initial_parts.append(common.design)
                lower_parts.append(bounds[0])
                upper_parts.append(bounds[1])
            lower_bounds = np.concatenate(lower_parts)
            upper_bounds = np.concatenate(upper_parts)
            initial_design = (
                np.concatenate(initial_parts)
                if prepared_initial is None
                else _candidate_vector(prepared_initial, lower_bounds.size, "initial design")
            )
        else:
            lower_bounds = _candidate_vector(
                prepared_bounds[0],
                self.dimension * assignment.number_of_groups,
                "assignment lower bounds",
            )
            upper_bounds = _candidate_vector(
                prepared_bounds[1], lower_bounds.size, "assignment upper bounds"
            )
            if np.any(lower_bounds > upper_bounds):
                raise ValueError("assignment bounds must be ordered")
            initial_design = (
                (lower_bounds + upper_bounds) / 2.0
                if prepared_initial is None
                else _candidate_vector(prepared_initial, lower_bounds.size, "initial design")
            )
        if np.any(initial_design < lower_bounds) or np.any(initial_design > upper_bounds):
            raise ValueError("initial design must lie within the assignment bounds")

        def objective(design: FloatArray) -> float:
            """Return the raw family cost; positive infinity rejects the design.

            Parameters
            ----------
            design : FloatArray
                Concatenated group design.

            Returns
            -------
            float
                Raw cost of ``design`` for ``assignment``.
            """
            return float(self.cost_function(np.asarray(design, dtype=np.float64), assignment))

        family_values = self._family_values(assignment)

        def equality(design: FloatArray) -> FloatArray:
            """Return the raw complete-family equality residuals of one packed design.

            Parameters
            ----------
            design : FloatArray
                Packed complete-family group coordinates.

            Returns
            -------
            FloatArray
                Flat equality residuals; zero is exact satisfaction.
            """
            assert family_values is not None
            return family_values(design)[1]

        result = _solve_bounded_subproblem(
            self.optimizer,
            self.optimizer_options,
            objective,
            initial_design,
            lower_bounds,
            upper_bounds,
            self._inequality(assignment, family_values),
            None if family_values is None else equality,
            membership=self._membership(assignment),
            feasibility_tolerance=self.feasibility_tolerance,
            reuse_observations=self.reuse_observations,
            linear_inequalities=(
                None
                if self.linear_inequalities is None
                else self.linear_inequalities.get(assignment)
            ),
            linear_equalities=(
                None if self.linear_equalities is None else self.linear_equalities.get(assignment)
            ),
        )
        # The retention options apply before the memo stores the result, so the memo of a
        # large enumeration holds no dropped diagnostics either.
        result = _retained(
            result,
            keep_solver_output=self.keep_solver_output,
            keep_evidence=self.keep_evidence,
        )
        if result.design is not None:
            self._store(assignment, result)
        return result

    def _store(self, assignment: AssignmentScheme, result: SubproblemResult) -> None:
        """Store a conclusive assignment result in the memo and in the shared store.

        Parameters
        ----------
        assignment : AssignmentScheme
            Canonical assignment of the result.
        result : SubproblemResult
            Verified result, or the unavailable result of a certified-infeasible group.

        Returns
        -------
        None
            No return value. Without :attr:`shared_subproblems`, only the memo stores it.
        """
        self.search.memo.store_subproblem(assignment, result)
        if self.shared_subproblems is not None:
            self.shared_subproblems[assignment.groups] = result

    def _inequality(
        self,
        assignment: AssignmentScheme,
        family_values: Callable[[FloatArray], tuple[FloatArray, FloatArray]] | None,
    ) -> Callable[[FloatArray], FloatArray]:
        """Return the raw inequality residuals of a design of ``assignment``.

        The layout holds one membership-signed cumulative score per group, then the
        per-group user residuals of every group (see :func:`component_product_family_constraints`),
        then the complete-family inequalities. A value at or below zero is satisfied; infinite
        signals are kept, and the solve step gives the solver finite placeholders.

        The member regions and their membership boxes are read once here, not at every solver
        request; :func:`_SubsetSearch.start` validated the regions. With ``reuse_observations``,
        each group keeps the score and the user residuals of its recent blocks. The solver
        estimates derivatives by finite differences: each step changes one coordinate, so it
        changes one group block and repeats every other block. A repeated block then costs no
        classification and no ``constraint_function`` call (exact observation reuse). The memo
        keeps ``2 * (dimension + 1)`` blocks per group, which covers the base block and the
        steps of one derivative estimate.

        Parameters
        ----------
        assignment : AssignmentScheme
            Grouping whose designs are checked.
        family_values : Callable[[FloatArray], tuple[FloatArray, FloatArray]] | None
            Complete-family residuals of a packed design (see :meth:`_family_values`), or
            ``None`` without a family constraint.

        Returns
        -------
        Callable[[FloatArray], FloatArray]
            Function that maps a concatenated group design to its inequality residual vector.
        """
        dimension = self.dimension
        group_regions = tuple(
            tuple(self.search.regions[index] for index in members)
            for members in assignment.memberships
        )
        group_boxes = tuple(
            tuple(region.membership_box for region in members) for members in group_regions
        )
        constraint_function = self.constraint_function
        constraint_kwargs = dict(self.constraint_options or {})
        use_variant_score = self.use_variant_score
        # Each group scores the regions of its members with the weights of its members.
        group_policies = tuple(
            _member_policy(self.variant_score_policy, members) for members in assignment.memberships
        )

        def block_function(group: int) -> Callable[[FloatArray], tuple[float, FloatArray]]:
            """Return the function that scores one block of ``group`` and checks its residuals.

            Parameters
            ----------
            group : int
                Zero-based group label.

            Returns
            -------
            Callable[[FloatArray], tuple[float, FloatArray]]
                Function of one block that returns its membership-signed cumulative score (see
                :func:`component_cumulative_score`) and its flat user residuals.
            """

            def evaluate_block(block: FloatArray) -> tuple[float, FloatArray]:
                """Return the signed score and the user residuals of one group block.

                Parameters
                ----------
                block : FloatArray, shape (dimension,)
                    Finite design of the group.

                Returns
                -------
                tuple[float, FloatArray]
                    Signed score, at most zero exactly when every member region accepts the
                    block, and the flat residuals of ``constraint_function`` (empty without it).

                Raises
                ------
                TypeError
                    If ``constraint_function`` returns a tuple.
                ValueError
                    If a region score or a residual is NaN.
                """
                inside, scores = _memberships_and_scores(
                    group_regions[group], block[None, :], group_boxes[group]
                )
                score = _membership_signed(
                    _aggregate_region_scores(scores, use_variant_score, group_policies[group]),
                    inside,
                )
                residual = (
                    np.empty(0, dtype=np.float64)
                    if constraint_function is None
                    else _inequality_values(
                        constraint_function(block, **constraint_kwargs), "constraint_function"
                    )
                )
                return float(score[0]), residual

            if self.reuse_observations:
                return _remembered(evaluate_block, 2 * (dimension + 1))
            return evaluate_block

        blocks = tuple(block_function(group) for group in range(len(group_regions)))

        def evaluate(design: FloatArray) -> FloatArray:
            """Return the region, per-group, and complete-family inequality residuals.

            Parameters
            ----------
            design : FloatArray, shape (number_of_groups * dimension,)
                Concatenated group designs, one block of ``dimension`` values per group.

            Returns
            -------
            FloatArray
                Inequality residuals in the documented layout.

            Raises
            ------
            ValueError
                If the design is not finite or its width does not match the assignment, or a
                residual is NaN.
            """
            values = np.asarray(design, dtype=np.float64).reshape(-1)
            if values.size != dimension * len(blocks) or not np.all(np.isfinite(values)):
                raise ValueError("designs must be finite and match the assignment groups")
            parts = [
                block(values[group * dimension : (group + 1) * dimension])
                for group, block in enumerate(blocks)
            ]
            scores = np.asarray([score for score, _ in parts], dtype=np.float64)
            residual = np.concatenate((scores, *(part for _, part in parts)))
            if family_values is None:
                return residual
            return np.concatenate((residual, family_values(values)[0]))

        return evaluate

    def _membership(self, assignment: AssignmentScheme) -> Callable[[FloatArray], bool]:
        """Return the authoritative membership check of a design of ``assignment``.

        Parameters
        ----------
        assignment : AssignmentScheme
            Grouping whose designs are checked.

        Returns
        -------
        Callable[[FloatArray], bool]
            Function that returns whether every group block lies in all of its members' regions.
            The check has no tolerance. It classifies at every call and reuses no observation,
            so the verification of a point stays independent of the solver requests. The member
            regions and their membership boxes are read once here.
        """
        dimension = self.dimension
        group_regions = tuple(
            tuple(self.search.regions[index] for index in members)
            for members in assignment.memberships
        )
        group_boxes = tuple(
            tuple(region.membership_box for region in members) for members in group_regions
        )

        def inside(design: FloatArray) -> bool:
            """Return whether every member region accepts its group block.

            Parameters
            ----------
            design : ndarray of shape (n_groups * dimension,)
                Packed group coordinates in assignment label order.

            Returns
            -------
            bool
                True when each group block is accepted by every region of that group.
                The check uses region membership without an additional solver tolerance.
            """
            return all(
                bool(
                    _memberships_and_scores(
                        members,
                        design[None, group * dimension : (group + 1) * dimension],
                        boxes,
                    )[0][0]
                )
                for group, (members, boxes) in enumerate(
                    zip(group_regions, group_boxes, strict=True)
                )
            )

        return inside

    def _family_values(
        self, assignment: AssignmentScheme
    ) -> Callable[[FloatArray], tuple[FloatArray, FloatArray]] | None:
        """Return the complete-family inequality and equality residuals of ``assignment``.

        Parameters
        ----------
        assignment : AssignmentScheme
            Grouping passed to the family constraint.

        Returns
        -------
        Callable[[FloatArray], tuple[FloatArray, FloatArray]] | None
            Function that maps a packed design to its flat inequality and equality residuals,
            or ``None`` without ``family_constraint_function``. The inequality and the
            equality callbacks of the solve read the same pair. With ``reuse_observations``,
            one family constraint call per distinct design serves both; the memo keeps the
            designs of one finite-difference sweep, ``2 * (width + 1)`` for the packed width.
        """
        family_function = self.family_constraint_function
        if family_function is None:
            return None
        family_kwargs = dict(self.family_constraint_options or {})

        def evaluate(design: FloatArray) -> tuple[FloatArray, FloatArray]:
            """Return the raw family residuals of one packed design.

            Parameters
            ----------
            design : FloatArray
                Packed complete-family group coordinates.

            Returns
            -------
            tuple[FloatArray, FloatArray]
                Flat inequality and equality residuals without NaN.
            """
            values = np.asarray(design, dtype=np.float64).reshape(-1)
            return _family_constraint_values(family_function(values, assignment, **family_kwargs))

        if self.reuse_observations:
            return _remembered(evaluate, 2 * (self.dimension * assignment.number_of_groups + 1))
        return evaluate


def _candidate_vector(value: ArrayLike, size: int, name: str) -> FloatArray:
    """Return a finite one-dimensional vector of length ``size``; reject other shapes.

    Parameters
    ----------
    value : ArrayLike
        Candidate vector.
    size : int
        Required length.
    name : str
        Argument name used in the error message.

    Returns
    -------
    FloatArray, shape (size,)
        The finite vector.

    Raises
    ------
    ValueError
        If the shape differs or a value is not finite.
    """
    vector = as_float_array(value, name=name)
    if vector.ndim != 1 or vector.size != size or np.any(~np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return vector


def _assignment_from_labels(
    values: object,
    n_variants: int,
    lower_bounds: NDArray[np.int64],
    upper_bounds: NDArray[np.int64],
) -> AssignmentScheme:
    """Convert reduced or full metaheuristic labels to a canonical assignment.

    Reduced labels omit variant 0, must lie inside the integer bounds, and receive a leading zero.
    Full labels need only be nonnegative. Both are relabeled by first appearance, which keeps the
    memberships and gives equivalent labelings one memo key.

    Parameters
    ----------
    values : object
        Labels proposed by the metaheuristic, of length ``n_variants - 1`` (reduced) or
        ``n_variants`` (full).
    n_variants : int
        Number of product variants.
    lower_bounds, upper_bounds : NDArray[np.int64], shape (n_variants - 1,)
        Inclusive integer bounds of the reduced labels.

    Returns
    -------
    AssignmentScheme
        Canonical assignment.

    Raises
    ------
    ValueError
        Labels are not a finite real integer vector of an accepted width, violate the reduced
        bounds, or contain negative full labels.
    """
    raw = np.asarray(values)
    if raw.ndim != 1 or np.iscomplexobj(raw) or not np.all(np.isfinite(raw)):
        raise ValueError("metaheuristic assignments must be a finite real vector")
    rounded = np.rint(raw)
    if not np.array_equal(raw, rounded):
        raise ValueError("metaheuristic assignments must contain integers")
    integer = np.asarray(rounded, dtype=np.int64)
    if integer.size == n_variants - 1:
        if np.any(integer < lower_bounds) or np.any(integer > upper_bounds):
            raise ValueError("metaheuristic assignment is outside its integer bounds")
        integer = np.concatenate((np.zeros(1, dtype=np.int64), integer))
    elif integer.size != n_variants:
        raise ValueError("metaheuristic assignment has the wrong number of entries")
    return canonicalize_assignment(integer)
