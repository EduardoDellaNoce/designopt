# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Optimize measures and scores derived from bottom-up mapping responses.

The main entry point returns a MappedOptimizationResult: the reconstructed full design, the
free-coordinate solver result, and the retained ResponseRecord evidence of the mapping calls. The
Pareto entry point returns a MappedParetoResult with the reconstructed archive instead. Separate
matrices hold performance and physical feasibility measures. The mapping and evaluator interfaces
are the core protocols ``designoptpy.core.BottomUpMapping`` and
``designoptpy.core.DesignEvaluator``.
The workflow restores fixed design coordinates before it calls the mapping and reuses stored
responses. The shared response cache avoids duplicate model work across objective and constraint
requests. It stores the latest ``response_cache_size`` distinct free-coordinate request matrices
(by default only the latest one). Only a request with exactly a stored matrix reuses its
response. This reuse assumes a deterministic mapping. ``noisy_repeat_evaluations=True`` disables
it and qualifies the returned design with one fresh final observation.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import (
    BottomUpMapping,
    DesignEvaluator,
    coerce_evaluation,
    coerce_mapping_result,
)
from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.evaluation import (
    ScoreFunction,
    ScoreOptions,
    deficit_to_label_score,
    finite_solver_residuals,
)
from designoptpy.point.adapters import ScipyMinimizeOptions
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.methods.pareto_search import ParetoSearchOptions, pareto_hypervolume
from designoptpy.point.problem import (
    Bounds,
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
    _as_real_scalar,
    as_points,
)
from designoptpy.point.results import (
    BayesianOptimizationResult,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
)
from designoptpy.point.workflow_dispatch import SolverFunction, SolverOptions, solve

# Performance matrix, physical-feasibility matrix, and metadata of one model batch.
type _ResponseParts = tuple[FloatArray, FloatArray, object | None]
# Combined constraint mapper: (performance, physical) -> (inequality, equality).
type _CombinedMapper = Callable[
    [FloatArray, FloatArray], tuple[FloatArray | float | None, FloatArray | float | None]
]


@dataclass(frozen=True, slots=True, eq=False)
class ResponseRecord(ImmutableArrayRecord):
    """One mapped design evaluation retained by a high-level workflow.

    The record retains design rows, performance measures, physical feasibility measures, and
    response metadata.
    Each record describes one uncached mapping call. Pairing inputs and outputs explains the
    derived objective and residuals.

    Attributes
    ----------
    designs : FloatArray
        Full design rows evaluated by the response mapping.
    performance : FloatArray
        Performance response columns aligned with the design rows.
    physical_feasibility : FloatArray
        Physical feasibility response columns aligned with the design rows.
    metadata : object | None
        Optional response metadata retained with the mapping response.
    """

    designs: FloatArray
    performance: FloatArray
    physical_feasibility: FloatArray
    metadata: object | None = None


@dataclass(frozen=True, slots=True, eq=False)
class MappedOptimizationResult(ImmutableArrayRecord):
    """Optimization result plus reconstructed design and mapping history.

    The result holds the reconstructed full candidate and underlying free-coordinate solver
    result. It retains mapping records according to ``response_retention`` and reports actual
    uncached model rows separately. Caching and record limits affect retained evidence, not the
    full model work count.

    Attributes
    ----------
    design : FloatArray
        Full reconstructed selected design with fixed coordinates restored.
    objective : float
        Reported scalar objective of the selected design. It is positive infinity when the model
        rejected the selected observation (raw ``+inf``), because the finite rejection
        placeholder of the solver is not an objective value. In noisy mode it is the objective of
        the fresh final observation on the solver's objective scale. This scale applies the
        scalarization and constraint terms of ``optimization.evaluation_options`` to the fresh
        mapped values. Otherwise it equals
        ``optimization.objective_value``. It is NaN (unavailable) when the evaluation budget
        denied the initial batch, because the solver evaluated no design.
    optimization : OptimizationResult
        Solver result for the free coordinate problem, with the final qualification applied to
        ``feasible``, ``success``, ``status``, and ``message``. A failed qualification reports
        status REJECTED_DESIGN, FINAL_FEASIBILITY_FAILED, or FINAL_OBJECTIVE_THRESHOLD_FAILED;
        ``solver_status`` keeps the termination of the solver run. A non-Bayesian copy also
        reports the qualified objective in ``objective_value``. A Bayesian copy reports positive
        infinity for a rejected design (REJECTED_DESIGN) and otherwise keeps the objective of its
        selected observation, because that record identifies the observation by index.
    evaluations : tuple[ResponseRecord, ...]
        Mapping response records selected by the configured retention policy.
    number_of_evaluations : int
        Actual uncached model rows, independent of response retention. It includes the final
        observation of noisy mode and any final observation of the selected design.
    response_retention : {"none", "metrics", "all"}
        Effective retained-response policy; metrics keeps first and final records.
    responses_truncated : bool
        Whether an explicit response-record cap discarded earlier records.
    final_evaluation : ResponseRecord | None
        Mapping record that qualified the returned design, the evidence behind ``feasible``,
        ``status``, and the reported objective. In noisy mode it is the fresh final observation;
        the returned objective and the final constraint check both come from it. In
        deterministic mode it is the response of the returned design that final qualification
        reused or observed once more. None after a denied initial batch. None also for a
        deterministic Bayesian result. There ``optimization.selected_observation_index``
        identifies its qualifying observation without a new model row, and
        ``response_retention="all"`` keeps the mapping record of the batch that holds it.
    """

    design: FloatArray
    objective: float
    optimization: OptimizationResult
    evaluations: tuple[ResponseRecord, ...]
    number_of_evaluations: int = 0
    response_retention: Literal["none", "metrics", "all"] = "metrics"
    responses_truncated: bool = False
    final_evaluation: ResponseRecord | None = None


@dataclass(frozen=True, slots=True, eq=False)
class MappedParetoResult(ImmutableArrayRecord):
    """Mapped Pareto archive with reconstructed designs and per-row rejection evidence.

    The result holds the nondominated archive of a mapped multiobjective search. A Pareto archive
    is a set of feasible tradeoffs in which no design is no worse in every objective and strictly
    better in
    at least one. Each archive row is reconstructed into a full design. Each row is qualified
    against one model observation of its design: a raw ``+inf`` response rejects the row and
    sets its objective row to positive infinity. In noisy mode the observation is fresh, and a
    mapped residual above ``constraint_tolerance`` also fails the row.

    Attributes
    ----------
    designs : FloatArray
        Full archive designs with fixed coordinates restored, shape (n_archive, n_variables).
    objectives : FloatArray
        Objective rows aligned with ``designs``, shape (n_archive, n_objectives). In noisy mode
        they come from the fresh archive observation. A rejected row holds positive infinity in
        every column.
    rejected : BoolArray
        Boolean mask, shape (n_archive,). True marks an archive design that the model rejected.
    final_feasible : BoolArray
        Boolean mask, shape (n_archive,). True marks a row that passed the final check of its
        observation. In deterministic mode it equals ``~rejected``. In noisy mode it also
        requires mapped inequality residuals and absolute equality residuals within
        ``constraint_tolerance``. ``optimization.feasible`` is True only when every row
        passes.
    optimization : MultiobjectiveOptimizationResult
        Pareto-search result for the free-coordinate problem. When any archive row fails its
        final check, it is a copy with ``feasible`` and ``success`` False. Its status is
        REJECTED_DESIGN (any rejected row) or FINAL_FEASIBILITY_FAILED. ``solver_status`` keeps
        the loop termination. Otherwise it is unchanged.
    evaluations : tuple[ResponseRecord, ...]
        Mapping response records selected by the configured retention policy.
    final_evaluation : ResponseRecord | None
        Observation of the archive designs used for the final check, or None for an empty
        archive.
    number_of_evaluations : int
        Actual uncached model rows, including the archive observation.
    response_retention : {"none", "metrics", "all"}
        Effective retained-response policy; metrics keeps first and final records.
    responses_truncated : bool
        Whether an explicit response-record cap discarded earlier records.
    """

    designs: FloatArray
    objectives: FloatArray
    rejected: BoolArray
    final_feasible: BoolArray
    optimization: MultiobjectiveOptimizationResult
    evaluations: tuple[ResponseRecord, ...]
    final_evaluation: ResponseRecord | None = None
    number_of_evaluations: int = 0
    response_retention: Literal["none", "metrics", "all"] = "metrics"
    responses_truncated: bool = False


def optimize_quantities_of_interest(
    mapping: BottomUpMapping,
    initial_design: object,
    lower: object,
    upper: object,
    objective: Callable[[FloatArray, FloatArray], FloatArray | float],
    *,
    inequality: Callable[[FloatArray, FloatArray], FloatArray | float] | None = None,
    equality: Callable[[FloatArray, FloatArray], FloatArray | float] | None = None,
    combined: Callable[
        [FloatArray, FloatArray],
        tuple[FloatArray | float | None, FloatArray | float | None],
    ]
    | None = None,
    fixed_variables: object | None = None,
    solver: str | SolverFunction = "scipy-minimize",
    options: SolverOptions | None = None,
    response_retention: Literal["none", "metrics", "all"] = "metrics",
    maximum_response_records: int | None = None,
    evaluation_budget: EvaluationBudget | None = None,
    noisy_repeat_evaluations: bool = False,
    constraint_tolerance: float | None = None,
    response_cache_size: int = 1,
) -> MappedOptimizationResult:
    """Optimize arbitrary quantities derived from one cached bottom-up response.

    The function returns a full reconstructed candidate from a solver that varies only free
    design coordinates. It maps objective and constraint values from performance and physical
    response arrays. It reuses a stored response only for an identical free-coordinate matrix.
    By default it stores only the latest response. It retains records independently of that
    cache.

    The function retains raw infinite requirement signals. A positive-infinity response rejects
    its row. Mappers receive only nonrejected rows. Multiple objective columns retain solver
    scalarization. Supplied mappers must handle an empty batch to establish unknown output widths.
    Once a width is known, an all-rejected batch does not call that mapper.
    Rejected rows use the finite placeholders objective 1 and residual 0, and a permanent
    rejection inequality. A rejected selected design reports the objective positive infinity.
    An inequality mapper may return negative infinity only in a row whose raw response contains
    negative infinity; it then becomes a finite satisfied solver residual.
    Ordinary mapper outputs remain finite; NaN always raises an error.

    Bottom-up mapping calculates model responses from design coordinates.
    The cache stores the latest ``response_cache_size`` distinct inputs and their responses, so
    identical requests can reuse model work.
    Saving the response for identical requests is caching. It assumes a deterministic mapping.
    A row subset of a stored batch is a new request, so it evaluates the mapping again. This
    rule never pairs a row with the metadata of another batch.

    With ``noisy_repeat_evaluations=True``, every solver request evaluates the mapping again.
    After the solve, one fresh final observation of the returned design supplies the returned
    objective and the final constraint evidence, so both describe the same model response.

    Parameters
    ----------
    mapping : BottomUpMapping
        Bottom-up response provider for full design rows. Its ``response`` method returns a
        result that :func:`designoptpy.core.coerce_mapping_result` accepts. An absent output
        group becomes a zero-column matrix with one row per design.
    initial_design : object
        One initial design, as a vector or a one-row sample-major matrix, or an empty start
        with zero rows (for example ``np.empty((0, n_variables))``).
        Population solvers generate candidates from this design and the bounds.
        Fixed coordinates retain this design's values for every candidate.
        An empty start requires full ordered bounds and no fixed variable. The solver then
        receives a ``(0, n_free)`` initial design; a solver that needs a start raises an error.
    lower : object
        Lower bounds for every design coordinate or only the nonfixed coordinates.
        For nonfixed-only bounds, use their original design coordinate order.
        For nonfixed-only input, the initial design supplies fixed-coordinate lower bounds.
    upper : object
        Upper bounds with the same width and coordinate order as lower.
        The initial design supplies the fixed-coordinate upper bounds for nonfixed-only input.
    objective : Callable[[FloatArray, FloatArray], FloatArray | float]
        Mapper called as objective(performance, physical_feasibility).
        Both inputs have the same usable design rows and one column per response quantity.
        The mapper returns objective columns with one row per input row. One column defines a
        scalar objective.
        Rejected rows are omitted. An empty batch can establish an unknown output width.
    inequality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Optional mapper called with the same two response matrices as objective.
        The mapper returns inequality residual columns; values <= 0 are feasible. Negative
        infinity marks
        an inactive inequality and is valid only in a row whose raw performance or physical
        response contains negative infinity; otherwise it raises ``ValueError``.
    equality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Optional mapper called with the same two response matrices as objective.
        The mapper returns equality residual columns; zero values are feasible.
    combined : Callable[[FloatArray, FloatArray], tuple[...]] | None
        Optional constraint mapper called as ``combined(performance, physical_feasibility)``
        that returns the pair ``(inequality, equality)``. One call per batch of usable rows
        serves both groups, so a mapper that shares work between the groups computes it
        once. Each group follows the rules of its separate mapper: the inequality group may
        hold negative infinity only in a row with a raw negative infinity, the equality
        group must be finite, and each group keeps its width. ``None`` or an empty vector
        is an absent group with zero columns. While a width is unknown, a batch without
        usable rows calls the mapper once with zero-row matrices to learn both widths.
        ``combined`` cannot be mixed with ``inequality`` or ``equality``; the mix raises
        ``ValueError`` before any model call.
    fixed_variables : object | None
        Boolean mask with one entry per design variable; true entries stay at their initial values.
        None leaves every coordinate free. At least one coordinate must remain free.
    solver : str | SolverFunction
        Optimization solver invoked by the workflow. ``"pareto-search"`` raises ``ValueError``;
        use :func:`optimize_quantities_of_interest_pareto` for a mapped Pareto front.
        The default is ``"scipy-minimize"``. Python only: the values ``"scipy-minimize"`` and
        ``"scipy-differential-evolution"`` select adapters that wrap SciPy. DesignOptRs fills
        these roles with its native ``"sqp"`` and ``"differential-evolution"`` solvers and has no
        counterpart. The DesignOptRs default is the native ``"sqp"``.
    options : SolverOptions | None
        Options record of the selected solver, for example ``ScipyMinimizeOptions`` for the
        default ``"scipy-minimize"``. A custom solver receives the value unchanged. Solver
        defaults are used when omitted.
    response_retention : {"none", "metrics", "all"}, default="metrics"
        The value selects whether the workflow retains no responses, first/final responses, or
        every uncached response.
        This control is independent of solver history and response caching.
    maximum_response_records : int or None
        Optional hard cap on retained records in ``all`` mode; the workflow keeps the newest
        records when full. Actual evaluated rows are always counted.
    evaluation_budget : EvaluationBudget | None
        Optional total solver callback row cap, including cache hits. Uncached model
        rows are reported separately in ``number_of_evaluations``. The final observation of
        the returned design is not a solver callback, so the budget does not limit it.
    noisy_repeat_evaluations : bool, default=False
        Request independent mapping observations. True evaluates the mapping again for every
        solver request and takes one fresh final observation of the returned design. The
        returned objective and the final constraint check then come from that observation.
        ``optimization.feasible`` is False when the final check fails, the solver verdict when
        it passes, and None when the solver gave no verdict. An ``OBJECTIVE_THRESHOLD`` stop is
        rechecked against the final objective; a failed recheck sets ``success`` False and the
        status FINAL_OBJECTIVE_THRESHOLD_FAILED.
    constraint_tolerance : float | None, default=None
        Finite nonnegative residual allowance of the final noisy-observation check, applied to
        the mapped inequality residuals and to the absolute mapped equality residuals. None uses
        the tolerance of the solver's own feasibility verdict, so both checks judge residuals
        alike. That tolerance is the ``constraint_tolerance`` that the result records (a Bayesian
        override). Otherwise it is the tolerance of the workflow's constraint source, 1e-6. An
        explicit value applies to the final observation only. Deterministic mode does not use it.
    response_cache_size : int, default=1
        Positive number of distinct solver request matrices whose responses the cache stores.
        The default 1 reuses only the latest request. A larger store also serves a request that
        repeats an older one. For example, a gradient solver estimates the objective gradient
        and then the constraint Jacobian by finite differences over the same probe designs. A
        size of ``2 * n_free + 1``, with ``n_free`` free coordinates, lets the constraint sweep
        reuse the objective sweep of one central difference. The reuse assumes a deterministic
        mapping. Noisy mode never reuses a response. For a deterministic mapping, the design,
        objective, and status stay the same. ``number_of_evaluations`` falls, ``evaluations``
        holds fewer records, and ``final_evaluation`` can be an earlier record of the same
        design. The store keeps up to this many records in memory.

    Returns
    -------
    MappedOptimizationResult
        Reconstructed full candidate, scalar objective, free-coordinate solver result, retained
        mapping response records, and the mapping record that qualified the returned design.
        The objective is positive infinity when the model rejected the selected design.

    Raises
    ------
    ValueError
        The inputs are invalid, or ``solver`` is ``"pareto-search"``. A mapper returns a value
        that its callback kind does not allow, or ``constraint_tolerance`` is negative or not
        finite. ``response_cache_size`` is not a positive integer. ``combined`` is mixed with
        ``inequality`` or ``equality``.
    TypeError
        ``noisy_repeat_evaluations`` is not a boolean or ``fixed_variables`` is not a boolean
        mask.

    Notes
    -----
    Final qualification checks the selected observation, independently of solver completion
    flags. In deterministic mode, the selected observation is a stored response when one
    describes exactly the returned design; otherwise the workflow observes that design once
    more. ``final_evaluation`` keeps that record. A Bayesian result supplies its selected
    observation by index instead and needs no model row. A raw ``+inf`` rejection then sets
    ``feasible`` and ``success`` False and the status REJECTED_DESIGN. A failed noisy residual
    check reports FINAL_FEASIBILITY_FAILED. Each failure keeps ``solver_status``, the termination
    of the solver run, because the qualification describes the returned design and not the run.
    When the evaluation budget denied the initial batch, the solver evaluated no design and
    reports a NaN objective. Then no final observation runs in either mode: ``objective`` stays
    NaN and ``optimization.feasible`` stays None.

    Noisy mode combines two checks of the returned design. The solver's own verdict covers
    every requirement that the solver received, with the solver's tolerance. It includes the
    bounds, linear constraints, and integer variables that this workflow does not see. The final
    observation check requires no raw ``+inf`` rejection and mapped residuals within
    ``constraint_tolerance`` (by default the solver's tolerance). ``feasible`` is True only when
    both pass. It is None when the final check passes and the solver gave no verdict, because
    requirements that only the solver sees stay unverified.

    For initial_design=[2, 5, 7] and fixed_variables=[False, True, False],
    lower=[0, 3] and upper=[4, 9] bound coordinates 0 and 2.
    Coordinate 1 stays at 5; both reconstructed bounds for that coordinate equal 5.
    The solver varies only the free coordinates.
    The mapping receives reconstructed full designs.
    """

    return _optimize_mapped_quantities(
        lambda designs: _mapping_measures(mapping, designs),
        initial_design,
        lower,
        upper,
        objective,
        inequality=inequality,
        equality=equality,
        combined=combined,
        fixed_variables=fixed_variables,
        solver=solver,
        options=options,
        response_retention=response_retention,
        maximum_response_records=maximum_response_records,
        evaluation_budget=evaluation_budget,
        noisy_repeat_evaluations=noisy_repeat_evaluations,
        constraint_tolerance=constraint_tolerance,
        response_cache_size=response_cache_size,
    )


def optimize_quantities_of_interest_pareto(
    mapping: BottomUpMapping,
    initial_design: object,
    lower: object,
    upper: object,
    objective: Callable[[FloatArray, FloatArray], FloatArray],
    *,
    inequality: Callable[[FloatArray, FloatArray], FloatArray | float] | None = None,
    equality: Callable[[FloatArray, FloatArray], FloatArray | float] | None = None,
    combined: Callable[
        [FloatArray, FloatArray],
        tuple[FloatArray | float | None, FloatArray | float | None],
    ]
    | None = None,
    fixed_variables: object | None = None,
    options: ParetoSearchOptions | None = None,
    response_retention: Literal["none", "metrics", "all"] = "metrics",
    maximum_response_records: int | None = None,
    evaluation_budget: EvaluationBudget | None = None,
    noisy_repeat_evaluations: bool = False,
    constraint_tolerance: float | None = None,
    response_cache_size: int = 1,
) -> MappedParetoResult:
    """Approximate the Pareto front of quantities derived from one cached bottom-up response.

    The function runs ``pareto-search`` on the mapped objective columns and returns the
    reconstructed archive. The objective mapper returns two or more columns, one per minimized
    quantity, so the search keeps the objectives separate instead of scalarizing them. Constraint
    mappers, raw rejection, the response cache, and response retention follow
    :func:`optimize_quantities_of_interest`. The cache assumes a deterministic mapping, unless
    ``noisy_repeat_evaluations`` is True.

    After the search, the workflow observes the archive designs once and qualifies each row:

    1. The workflow observes the archive. Deterministic mode reuses a stored response when it
       holds exactly these rows. Noisy mode observes every archive design once more.
    2. It rejects each row with a raw ``+inf`` response: ``rejected`` is True and its objective
       row is positive infinity.
    3. In noisy mode, it takes the returned objective rows from the mapped objective of the
       fresh observation. It fails each row whose mapped inequality residual, or absolute
       mapped equality residual, exceeds ``constraint_tolerance``.
    4. ``final_feasible`` keeps the per-row verdict. When any row fails, ``optimization`` is a
       copy with ``feasible`` and ``success`` False and the status REJECTED_DESIGN (any
       rejected row) or FINAL_FEASIBILITY_FAILED. ``solver_status`` keeps the loop termination.
    5. In noisy mode, a search that reached its hypervolume target is checked again: the
       hypervolume of the fresh objective rows must still reach the target. Otherwise
       ``optimization`` is a copy with ``success`` False, the status
       FINAL_OBJECTIVE_THRESHOLD_FAILED, and ``final_hypervolume`` of the fresh rows.

    The permanent rejection inequality normally keeps rejected rows out of the archive already.
    This check verifies the returned rows from the model evidence, independently of the solver
    tolerance. It costs up to one model row per archive design.
    Pareto objectives are not scalarized, so the fresh objective rows are already on the scale
    of the archive objectives.

    Parameters
    ----------
    mapping : BottomUpMapping
        Bottom-up response provider for full design rows, as for
        :func:`optimize_quantities_of_interest`.
    initial_design : object
        One initial design, as a vector or one-row matrix, or an empty start with zero rows.
        The Pareto search adds generated members to complete its population. An empty start
        requires full ordered bounds and no fixed variable.
    lower, upper : object
        Bounds for every design coordinate or only for the nonfixed coordinates, as for
        :func:`optimize_quantities_of_interest`.
    objective : Callable[[FloatArray, FloatArray], FloatArray]
        Mapper called as objective(performance, physical_feasibility) on usable rows. The mapper
        returns one row per input row and at least two objective columns.
    inequality, equality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Optional constraint mappers with the rules of :func:`optimize_quantities_of_interest`.
    combined : Callable[[FloatArray, FloatArray], tuple[...]] | None
        Optional mapper that returns ``(inequality, equality)`` in one call, with the rules
        of :func:`optimize_quantities_of_interest`. It cannot be mixed with ``inequality``
        or ``equality``.
    fixed_variables : object | None
        Boolean mask with one entry per design variable; true entries stay at their initial
        values. None leaves every coordinate free.
    options : ParetoSearchOptions | None
        Pareto-search controls. None uses the defaults of ``ParetoSearchOptions``.
    response_retention : {"none", "metrics", "all"}, default="metrics"
        The value selects whether the workflow retains no responses, first/final responses, or
        every uncached response.
    maximum_response_records : int or None
        Optional hard cap on retained records in ``all`` mode.
    evaluation_budget : EvaluationBudget | None
        Optional total solver callback row cap. The archive observation is not a solver callback.
    noisy_repeat_evaluations : bool, default=False
        Request independent mapping observations, as for
        :func:`optimize_quantities_of_interest`. True evaluates the mapping again for every
        solver request and observes every archive design once more after the search. The
        returned objective rows and the final residual check then come from that observation.
    constraint_tolerance : float | None, default=None
        Finite nonnegative residual allowance of the final noisy-observation check, applied to
        the mapped inequality residuals and to the absolute mapped equality residuals of each
        archive row. None uses the tolerance of the Pareto search's own feasibility verdict,
        the workflow's constraint-source tolerance 1e-6. Deterministic mode does not use it.
    response_cache_size : int, default=1
        Positive number of distinct solver request matrices whose responses the cache stores,
        as for :func:`optimize_quantities_of_interest`. The default 1 reuses only the latest
        request.

    Returns
    -------
    MappedParetoResult
        Reconstructed full archive designs, objective rows, per-row rejection and final
        feasibility masks, the Pareto-search result, retained responses, the archive
        observation, and actual model rows.

    Raises
    ------
    ValueError
        The inputs are invalid, or the objective mapper returns fewer than two columns. A mapper
        returns a value that its callback kind does not allow, or ``constraint_tolerance`` is
        negative or not finite. ``response_cache_size`` is not a positive integer.
        ``combined`` is mixed with ``inequality`` or ``equality``.
    TypeError
        ``noisy_repeat_evaluations`` is not a boolean.

    Notes
    -----
    Pareto search ranks feasible members by nondominated fronts and crowding distance and ranks
    infeasible members by their summed overall constraint violation. Success does not certify
    that the complete Pareto front was found.
    """
    if not isinstance(noisy_repeat_evaluations, bool):
        raise TypeError("noisy_repeat_evaluations must be a boolean.")
    _check_constraint_mappers(inequality, equality, combined)
    explicit_tolerance = _explicit_constraint_tolerance(constraint_tolerance)
    initial, bounds, fixed = _workflow_inputs(initial_design, lower, upper, fixed_variables)
    cache = _ResponseCache(
        lambda designs: _mapping_measures(mapping, designs),
        initial,
        fixed,
        response_retention,
        maximum_response_records,
        noisy=noisy_repeat_evaluations,
        cache_size=response_cache_size,
    )

    def mapped_objective(free_points: FloatArray) -> FloatArray:
        """Return the mapped objective columns of free design rows.

        Parameters
        ----------
        free_points : FloatArray
            Free design coordinates, with samples in rows and coordinates in columns.

        Returns
        -------
        FloatArray
            Objective rows, shape (n_samples, n_objectives); rejected rows hold placeholders.
        """
        return _mapped_values(cache, cache.evaluate(free_points), objective, "objective")

    free_problem = OptimizationProblem(
        objective=mapped_objective,
        initial_design=initial[:, ~fixed],
        bounds=Bounds(bounds.lower[~fixed], bounds.upper[~fixed]),
        constraints=_mapped_constraints(cache, inequality, equality, combined),
        evaluation_budget=evaluation_budget,
    )
    optimization = solve(free_problem, "pareto-search", options=options)
    if not isinstance(optimization, MultiobjectiveOptimizationResult):
        raise TypeError("pareto-search must return a MultiobjectiveOptimizationResult.")
    # Step 1: observe the archive once. Noisy mode requests a fresh observation of every row.
    archive = optimization.pareto_designs
    final_evaluation: ResponseRecord | None = None
    objectives = np.array(optimization.pareto_objectives, dtype=np.float64)
    rejected = np.zeros(archive.shape[0], dtype=np.bool_)
    final_feasible = np.zeros(archive.shape[0], dtype=np.bool_)
    if archive.shape[0]:
        final_evaluation = cache.evaluate(archive, fresh=noisy_repeat_evaluations)
        # Step 2: a raw +inf response rejects its row.
        rejected = _rejected_rows(final_evaluation)
        final_feasible = ~rejected
        if noisy_repeat_evaluations:
            # Step 3: the fresh observation supplies the returned objective rows and the final
            # residual check of each row. The last inequality column is the rejection signal,
            # which step 2 already owns. By default, the solver's tolerance judges the residuals.
            tolerance = _final_constraint_tolerance(explicit_tolerance, optimization, free_problem)
            objectives = _mapped_values(cache, final_evaluation, objective, "objective")
            final_inequality, final_equality = _constraint_values(
                cache, final_evaluation, inequality, equality, combined
            )
            residuals_violated = np.any(final_inequality[:, :-1] > tolerance, axis=1) | np.any(
                np.abs(final_equality) > tolerance, axis=1
            )
            final_feasible = final_feasible & ~residuals_violated
    objectives[rejected] = np.inf
    if not np.all(final_feasible):
        # Step 4: a failed archive row withdraws success. Both statuses (REJECTED_DESIGN and
        # FINAL_FEASIBILITY_FAILED) also make the derived property optimization.feasible False.
        # solver_status keeps the termination of the loop.
        any_rejected = bool(np.any(rejected))
        optimization = replace(
            optimization,
            success=False,
            status=OptimizationStatus.REJECTED_DESIGN
            if any_rejected
            else OptimizationStatus.FINAL_FEASIBILITY_FAILED,
            message="The model explicitly rejects an archive design."
            if any_rejected
            else "The final observation of an archive design violates a mapped constraint.",
        )
    elif (
        noisy_repeat_evaluations
        and optimization.success
        and optimization.status is OptimizationStatus.OBJECTIVE_THRESHOLD
        and optimization.hypervolume_reference_point is not None
        and optimization.objective_threshold is not None
    ):
        # Step 5: the target success rests on the solver's objective rows. The returned rows come
        # from the fresh observation, so the target must hold for them as well.
        # The recheck uses the hypervolume form of the search, so both values share their rounding.
        fresh_hypervolume = pareto_hypervolume(
            objectives,
            optimization.hypervolume_reference_point,
            options=None if options is None else options.hypervolume_options,
        )
        if fresh_hypervolume is None or fresh_hypervolume < optimization.objective_threshold:
            optimization = replace(
                optimization,
                success=False,
                status=OptimizationStatus.FINAL_OBJECTIVE_THRESHOLD_FAILED,
                message=(
                    "The hypervolume of the fresh final observation of the archive is below the "
                    "target."
                ),
                final_hypervolume=fresh_hypervolume,
            )
    return MappedParetoResult(
        designs=cache.expand(archive),
        objectives=objectives,
        rejected=rejected,
        final_feasible=final_feasible,
        optimization=optimization,
        evaluations=tuple(cache.history),
        final_evaluation=final_evaluation,
        number_of_evaluations=cache.number_of_evaluations,
        response_retention=response_retention,
        responses_truncated=cache.responses_truncated,
    )


def _mapping_measures(mapping: BottomUpMapping, designs: FloatArray) -> _ResponseParts:
    """Return the mapping measures of full designs with absent groups as empty matrices.

    Parameters
    ----------
    mapping : BottomUpMapping
        Bottom-up response provider.
    designs : FloatArray
        Full design rows with fixed coordinates restored.

    Returns
    -------
    _ResponseParts
        Performance and physical-feasibility measure matrices with one row per design,
        and the mapping metadata. An absent group has zero columns.
    """
    result = coerce_mapping_result(mapping.response(designs), designs.shape[0])
    absent = np.empty((designs.shape[0], 0))
    return (
        absent if result.performance is None else result.performance,
        absent if result.physical_feasibility is None else result.physical_feasibility,
        result.metadata,
    )


def _optimize_mapped_quantities(
    response: Callable[[FloatArray], _ResponseParts],
    initial_design: object,
    lower: object,
    upper: object,
    objective: Callable[[FloatArray, FloatArray], FloatArray | float],
    *,
    inequality: Callable[[FloatArray, FloatArray], FloatArray | float] | None = None,
    equality: Callable[[FloatArray, FloatArray], FloatArray | float] | None = None,
    combined: _CombinedMapper | None = None,
    fixed_variables: object | None = None,
    solver: str | SolverFunction = "scipy-minimize",
    options: SolverOptions | None = None,
    response_retention: Literal["none", "metrics", "all"] = "metrics",
    maximum_response_records: int | None = None,
    evaluation_budget: EvaluationBudget | None = None,
    objective_width: int | None = None,
    noisy_repeat_evaluations: bool = False,
    constraint_tolerance: float | None = None,
    physical_feasibility_check: bool = False,
    omit_constant_rejection: bool = False,
    response_cache_size: int = 1,
) -> MappedOptimizationResult:
    """Run the shared mapped workflow with an optionally known objective width.

    The workflow retains quantity mapper columns for solver scalarization. The performance-score
    entry point supplies width one, so entirely rejected rows never require its score callback.
    An unknown mapper width requires one empty usable batch to establish its output shape.
    The workflow keeps raw response evidence independent of the finite values supplied to
    solvers.

    The workflow has four steps:

    1. It validates the inputs and builds the free-coordinate problem on a shared response cache.
    2. It solves the problem with the selected solver.
    3. It finds the observation that qualifies the returned design: a fresh final observation in
       noisy mode, otherwise the selected observation.
    4. It qualifies the solver result with that observation, reports the objective, and keeps
       the qualifying mapping record in ``final_evaluation``.

    A NaN solver objective marks a run without an evaluated design: the evaluation budget denied
    the initial batch. Steps 3 and 4 then observe nothing, so no model row is added for a design
    that the solver never evaluated. Feasibility stays unavailable (``None``) and the objective
    stays NaN.

    Parameters
    ----------
    response : Callable[[FloatArray], _ResponseParts]
        Full-design response callback returning performance measures, physical feasibility
        measures, and response metadata for the same design rows.
    initial_design : object
        One finite full-design vector or row with shape (1, n_variables), inside the bounds.
        An empty start has shape (0, n_variables); compatible solvers generate their own starts.
    lower, upper : object
        Real ordered bounds for all variables or only free variables. An empty start requires
        full bounds. Outward infinite endpoints require support from the selected solver.
    objective : Callable[[FloatArray, FloatArray], FloatArray | float]
        Mapper from performance and physical-feasibility rows to objective columns. A scalar
        result represents one design and one objective.
    inequality, equality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Optional response-to-residual mappers, with one usable sample per row. Inequality
        residuals must be nonpositive; equality residuals must be zero, within their tolerance.
    combined : _CombinedMapper | None
        Optional mapper that returns both residual groups in one call; it excludes
        ``inequality`` and ``equality``.
    fixed_variables : object | None
        Boolean vector with shape (n_variables,). True holds a coordinate at its initial value.
        None leaves every coordinate free. At least one coordinate must remain free.
    solver : str | SolverFunction
        Selected scalar optimizer name or callable. The default selects scipy-minimize.
    options : SolverOptions | None
        Selected optimizer's native controls, or None for its defaults.
    response_retention : {'none', 'metrics', 'all'}
        The value selects no response history, mapped metrics only, or all observed measures and
        metadata.
        The default retains metrics. Deterministic stored-response reuse works under every policy.
    maximum_response_records : int | None
        Optional positive cap on retained response records. None retains every selected record.
    evaluation_budget : EvaluationBudget | None
        Optional total cap on solver callback rows, objective and constraint rows together.
    objective_width : int | None
        Known objective-column count, or None to learn the width from the objective mapper.
    noisy_repeat_evaluations : bool
        True disables response reuse and qualifies the design with a fresh final observation.
        The default false reuses deterministic response evidence.
    constraint_tolerance : float | None
        Finite nonnegative residual allowance for the final noisy-observation check, or None for
        the tolerance associated with the solver's own feasibility verdict.
    physical_feasibility_check : bool
        True also requires every raw physical deficit in the qualifying observation to be
        nonpositive. The performance-score entry point enables this final check.
    omit_constant_rejection : bool
        True lets the workflow give the solver no constraint source when the rejection
        inequality is the only constraint and is constant near the start; see
        :func:`_rejection_inequality_is_uninformative`. Only the performance-score entry point
        passes True, for the default gradient solver.
    response_cache_size : int
        Positive number of distinct request matrices whose responses the cache stores. The
        default 1 stores only the latest request.

    Returns
    -------
    MappedOptimizationResult
        Full candidate, qualified solver result, reported objective, raw response evidence,
        actual model row count, and the mapping record that qualified the returned design.

    Raises
    ------
    ValueError
        The solver returns a Pareto result, ``constraint_tolerance`` is negative or not finite,
        ``response_cache_size`` is not a positive integer, or ``combined`` is mixed with
        ``inequality`` or ``equality``.
    TypeError
        ``noisy_repeat_evaluations`` is not a boolean.
    """
    if not isinstance(noisy_repeat_evaluations, bool):
        raise TypeError("noisy_repeat_evaluations must be a boolean.")
    _check_constraint_mappers(inequality, equality, combined)
    explicit_tolerance = _explicit_constraint_tolerance(constraint_tolerance)
    initial, bounds, fixed = _workflow_inputs(initial_design, lower, upper, fixed_variables)
    cache = _ResponseCache(
        response,
        initial,
        fixed,
        response_retention,
        maximum_response_records,
        objective_width=objective_width,
        noisy=noisy_repeat_evaluations,
        cache_size=response_cache_size,
    )

    def mapped_objective(free_points: FloatArray) -> FloatArray | float:
        """Evaluate the objective through the configured mapping.

        The function restores fixed coordinates through the response cache. It passes
        performance and physical feasibility measures to ``objective``. The cache avoids
        reevaluating a stored identical free-coordinate matrix, except in noisy mode.

        Parameters
        ----------
        free_points : FloatArray
            Free design coordinates, with samples in rows and coordinates in columns.

        Returns
        -------
        FloatArray | float
            Objective value or objective array with one sample per row produced from the
            cached performance and physical-feasibility response.
        """
        response = cache.evaluate(free_points)
        return _solver_objective(_mapped_values(cache, response, objective, "objective"))

    # Step 1: the free-coordinate problem shares one response cache across the objective and
    # constraint callbacks.
    constraints: NonlinearConstraints | None = _mapped_constraints(
        cache, inequality, equality, combined
    )
    if omit_constant_rejection and _rejection_inequality_is_uninformative(
        cache,
        initial,
        bounds,
        fixed,
        inequality,
        equality,
        combined,
        noisy=noisy_repeat_evaluations,
        evaluation_budget=evaluation_budget,
    ):
        constraints = None
    free_problem = OptimizationProblem(
        objective=mapped_objective,
        initial_design=initial[:, ~fixed],
        bounds=Bounds(bounds.lower[~fixed], bounds.upper[~fixed]),
        constraints=constraints,
        evaluation_budget=evaluation_budget,
    )
    # Step 2: solve.
    optimization = solve(free_problem, solver, options=options)
    if isinstance(optimization, MultiobjectiveOptimizationResult):
        raise ValueError(
            "mapped scalar optimization cannot use pareto-search; "
            "use optimize_quantities_of_interest_pareto."
        )
    point = optimization.point.reshape(1, -1)
    final_evaluation: ResponseRecord | None = None
    if np.isnan(optimization.objective_value):
        # The budget denied the initial batch, so the solver evaluated no design. Observe
        # nothing more: qualification stays unavailable (feasible None) and the objective NaN.
        reported_objective = optimization.objective_value
    elif noisy_repeat_evaluations:
        # Steps 3 and 4, noisy mode: one fresh observation of the returned design supplies the
        # returned objective and the final constraint evidence, so both describe one response.
        final_evaluation = cache.evaluate(point, fresh=True)
        final_constraints = _constraint_values(
            cache, final_evaluation, inequality, equality, combined
        )
        if bool(_rejected_rows(final_evaluation)[0]):
            reported_objective = np.inf
        else:
            reported_objective = _final_objective(
                free_problem,
                optimization,
                _mapped_values(cache, final_evaluation, objective, "objective"),
                final_constraints,
            )
        optimization = _qualify_noisy_final_observation(
            optimization,
            final_evaluation,
            reported_objective,
            final_constraints,
            constraint_tolerance=_final_constraint_tolerance(
                explicit_tolerance, optimization, free_problem
            ),
            physical_feasibility_check=physical_feasibility_check,
            objective_threshold=_objective_threshold(optimization, options),
        )
    else:
        # Steps 3 and 4, deterministic mode: qualify the selected observation of the design and
        # keep its mapping record (None for a Bayesian result, qualified by index).
        optimization, final_evaluation = _qualify_rejection_evidence(
            cache, optimization, physical_feasibility_check=physical_feasibility_check
        )
        # A rejected design reports positive infinity instead of the finite solver placeholder.
        reported_objective = optimization.objective_value
    design = cache.expand(point)[0]
    return MappedOptimizationResult(
        design=design,
        objective=float(reported_objective),
        optimization=optimization,
        evaluations=tuple(cache.history),
        number_of_evaluations=cache.number_of_evaluations,
        response_retention=response_retention,
        responses_truncated=cache.responses_truncated,
        final_evaluation=final_evaluation,
    )


def optimize_performance_score(
    evaluator: DesignEvaluator,
    initial_design: object,
    lower: object,
    upper: object,
    *,
    performance_weight: ArrayLike = 1.0,
    physical_feasibility_weight: ArrayLike = 1.0,
    fixed_variables: object | None = None,
    score_good: ScoreFunction | str | None = None,
    score_bad: ScoreFunction | str | None = None,
    score_good_options: ScoreOptions = None,
    score_bad_options: ScoreOptions = None,
    solver: str | SolverFunction = "scipy-minimize",
    options: SolverOptions | None = None,
    response_retention: Literal["none", "metrics", "all"] = "metrics",
    maximum_response_records: int | None = None,
    evaluation_budget: EvaluationBudget | None = None,
    noisy_repeat_evaluations: bool = False,
    response_cache_size: int = 1,
) -> MappedOptimizationResult:
    """Minimize performance-deficit score subject to physical feasibility.

    The function returns a selected full design and its weighted performance deficit score under
    physical feasibility constraints. It uses the default deficit scoring rules or supplied good
    and bad scoring callbacks. The score ranks performance while separate weighted physical
    residuals enforce feasibility.

    A deficit is a signed requirement residual: positive values violate a requirement, while
    negative values give satisfaction margins.
    A sequence supplies arguments by order; a dictionary-like mapping supplies arguments by name.

    The solver tolerance guides the search; final feasibility uses the requirement label
    ``deficit <= 0``. After the solve, the workflow reads the raw physical deficits of the
    selected observation. If any of them is positive, the result reports ``feasible`` and
    ``success`` False and the status FINAL_FEASIBILITY_FAILED, whatever the solver reported. A
    raw ``+inf`` deficit rejects the design: the status is REJECTED_DESIGN and the reported
    objective is positive infinity. ``solver_status`` keeps the termination of the solver run.

    The solver normally receives the weighted physical residuals and a rejection inequality. With
    the default gradient solver, the workflow omits that inequality when it is the only
    constraint and constant near the start: no physical feasibility requirement, deterministic
    mode, and an accepted start strictly inside the free bounds (see Notes). The default solver
    is ``"scipy-minimize"`` with SLSQP, or ``ScipyMinimizeOptions`` with SLSQP or trust-constr;
    these methods estimate a constraint Jacobian by finite differences, so the constant column
    would cost model rows at every iterate. The name follows the rule of :func:`solve`: case and
    underscores do not matter, so ``"SciPy_Minimize"`` selects the same solver and the same
    omission. Other solvers keep the inequality.

    Parameters
    ----------
    evaluator : DesignEvaluator
        Provider of performance and physical-feasibility deficits with one sample per row.
        Its ``evaluate`` method returns a result that :func:`designoptpy.core.coerce_evaluation`
        accepts. A measure result, such as ``MappingResult``, raises TypeError.
    initial_design : object
        One initial design, as a vector or a one-row sample-major matrix, or an empty start
        with zero rows. Population solvers generate candidates from this design and the bounds.
        Fixed coordinates retain this design's values for every candidate. An empty start
        requires full ordered bounds and no fixed variable.
    lower : object
        Lower bounds for every design coordinate or only the nonfixed coordinates.
        For nonfixed-only bounds, use their original design coordinate order.
        For nonfixed-only input, the initial design supplies fixed-coordinate lower bounds.
    upper : object
        Upper bounds with the same width and coordinate order as lower.
        The initial design supplies the fixed-coordinate upper bounds for nonfixed-only input.
    performance_weight : array-like
        Strictly positive scalar or per-performance weight used in the deficit score.
    physical_feasibility_weight : array-like
        Strictly positive scalar or per-constraint multiplier for feasibility residuals.
    fixed_variables : object | None
        Boolean mask with one entry per design variable; true entries stay at their initial values.
        None leaves every coordinate free. At least one coordinate must remain free.
    score_good, score_bad : callable or str, optional
        Scoring rule forwarded to :func:`designoptpy.core.evaluation.deficit_to_label_score` for
        satisfying and violating performance rows. ``score_good`` names ``"geometric-mean"`` or
        ``"worst-case"``, and ``score_bad`` names ``"euclidean-norm"`` or ``"worst-case"``, compared
        exactly. A callable is a custom rule. The default score is the
        negative weighted geometric mean of margins for satisfying rows and the weighted
        Euclidean norm of violations for violating rows.
    score_good_options, score_bad_options : sequence or mapping, optional
        Positional or keyword arguments forwarded to the matching callback.
    solver : str | SolverFunction
        Optimization solver invoked by the workflow.
        The default is ``"scipy-minimize"``. Python only: the values ``"scipy-minimize"`` and
        ``"scipy-differential-evolution"`` select adapters that wrap SciPy. DesignOptRs fills
        these roles with its native ``"sqp"`` and ``"differential-evolution"`` solvers and has no
        counterpart. The DesignOptRs default is the native ``"sqp"``.
    options : SolverOptions | None
        Options record of the selected solver, for example ``ScipyMinimizeOptions`` for the
        default ``"scipy-minimize"``. A custom solver receives the value unchanged. Solver
        defaults are used when omitted.
    response_retention : {"none", "metrics", "all"}, default="metrics"
        Response retention, independent of solver history and evaluation counts.
    maximum_response_records : int or None
        Optional bound on retained records in ``all`` mode.
    evaluation_budget : EvaluationBudget | None
        Optional total solver callback row cap, including cached requests.
    noisy_repeat_evaluations : bool, default=False
        Request independent evaluator observations, as for
        :func:`optimize_quantities_of_interest`. The final check of the fresh observation is
        no raw ``+inf`` rejection and every raw physical deficit at most zero.
    response_cache_size : int, default=1
        Positive number of distinct solver request matrices whose responses the cache stores,
        as for :func:`optimize_quantities_of_interest`. The default 1 reuses only the latest
        request. A size of ``2 * n_free + 1`` lets the finite-difference sweep of the physical
        residuals reuse the objective sweep over the same probe designs.

    Returns
    -------
    MappedOptimizationResult
        Full selected candidate, weighted deficit score, qualified solver result, retained
        evaluator response records, and the evaluator record that qualified the returned
        design. The score is positive infinity when the evaluator rejected the selected design.

    Notes
    -----
    Omitted rejection inequality: the column is +1 for a rejected row and -1 otherwise, so near
    an accepted interior start it is the constant -1 and carries no information. The workflow
    observes the start once to count the physical columns and to read its rejection; the
    solver's first request reuses that response, so no model row is added. Without the column, a
    row that the evaluator rejects during the solve is seen only through the objective
    placeholder 1, and the solver follows another path. Evaluation counts and returned designs
    can therefore differ from a run with the column. The final qualification still reports
    REJECTED_DESIGN with the score ``+inf`` for a rejected returned design.

    The default score has a kink (no derivative) where an active requirement has zero margin:
    the geometric mean of the margins falls to zero there. A gradient solver started at such a
    design can stop at once. Start strictly inside or strictly outside the limits.

    The weighted physical residuals that the solver receives are ``finite_solver_residuals``
    of the raw deficits of the usable rows. Their signs equal the raw deficit signs, because the
    weights are positive and ``-inf`` maps to -1. A rejected row (any raw ``+inf``) gets the
    objective placeholder 1, the residual placeholder 0 in every physical column, and the
    rejection column +1. Its partial
    physical deficits are not trusted solver evidence, so all rejected rows rank equally in a
    solver that ranks infeasible rows by summed violation. A solver tolerance ``t`` accepts a
    residual up to ``t``, that is a raw deficit up to ``t / weight``. Such a design violates its
    requirement label, so final qualification reports it as infeasible. A Bayesian result
    supplies the selected observation through ``selected_constraints``; other results use the
    response of the returned design. After a denied initial batch, the solver evaluated no
    design, so no observation qualifies it: the score stays NaN and ``feasible`` stays None.

    For initial_design=[2, 5, 7] and fixed_variables=[False, True, False],
    lower=[0, 3] and upper=[4, 9] bound coordinates 0 and 2.
    Coordinate 1 stays at 5; both reconstructed bounds for that coordinate equal 5.
    The solver varies only the free coordinates.
    The evaluator receives reconstructed full designs.
    """

    def deficits(designs: FloatArray) -> _ResponseParts:
        """Return the evaluator deficits of full designs.

        :func:`designoptpy.core.coerce_evaluation` rejects a measure result. A measure is a raw
        quantity, and a deficit is its signed requirement residual. Scoring measures as
        deficits would rank designs by the wrong quantity.

        Parameters
        ----------
        designs : FloatArray
            Full design rows with fixed coordinates restored.

        Returns
        -------
        _ResponseParts
            Performance and physical-feasibility deficit matrices with one row per design,
            and the evaluator metadata.
        """
        evaluation = coerce_evaluation(evaluator.evaluate(designs), designs.shape[0])
        return (
            evaluation.performance_deficit,
            evaluation.physical_feasibility_deficit,
            evaluation.metadata,
        )

    def objective(performance: FloatArray, _physical: FloatArray) -> FloatArray:
        """Evaluate the locally defined scalar objective.

        The function returns the configured weighted deficit score for each performance row.
        Physical deficits use a separate constraint callback rather than entering this score
        formula.

        Parameters
        ----------
        performance : FloatArray
            Performance-deficit matrix with one sample per row.
        _physical : FloatArray
            Physical deficits accepted for the shared callback parameter list but unused.

        Returns
        -------
        ndarray of shape (n_samples,)
            Weighted deficit score per sample, using the configured good and bad scoring rules.
        """
        if score_good is None and score_bad is None:
            return _deficit_score(performance, performance_weight)
        _, score = deficit_to_label_score(
            performance,
            performance_weight,
            score_good=score_good,
            score_bad=score_bad,
            score_good_options=score_good_options,
            score_bad_options=score_bad_options,
        )
        return score

    def inequality(_performance: FloatArray, physical: FloatArray) -> FloatArray:
        """Evaluate the locally assembled inequality constraints.

        The function multiplies physical residual columns by positive weights and replaces
        inactive -infinity values with -1. A finite negative residual marks a satisfied inactive
        solver constraint while retained response evidence keeps its original output value. The
        workflow calls this
        mapper with the usable rows only, so it never receives a ``+inf`` deficit; rejected rows
        get the residual placeholder 0.

        Parameters
        ----------
        _performance : FloatArray
            Performance deficits accepted for the shared callback parameter list but unused.
        physical : FloatArray
            Physical-feasibility deficit matrix with one sample per row.

        Returns
        -------
        ndarray of shape (n_samples, n_physical_constraints)
            Weighted physical-feasibility residuals.
        """
        return finite_solver_residuals(physical, physical_feasibility_weight)

    # The name rule of solve: case and underscores do not change the selected solver.
    default_gradient_solver = (
        isinstance(solver, str) and solver.casefold().replace("_", "-") == "scipy-minimize"
    ) and (
        options is None
        or (
            isinstance(options, ScipyMinimizeOptions)
            and options.method.casefold() in ("slsqp", "trust-constr")
        )
    )
    return _optimize_mapped_quantities(
        deficits,
        initial_design,
        lower,
        upper,
        objective,
        inequality=inequality,
        fixed_variables=fixed_variables,
        solver=solver,
        options=options,
        response_retention=response_retention,
        maximum_response_records=maximum_response_records,
        evaluation_budget=evaluation_budget,
        objective_width=1,
        noisy_repeat_evaluations=noisy_repeat_evaluations,
        physical_feasibility_check=True,
        omit_constant_rejection=default_gradient_solver,
        response_cache_size=response_cache_size,
    )


class _ResponseCache:
    """Bounded exact-request response cache shared by mapped objectives and constraints.

    The cache stores the responses of the most recent distinct free-coordinate request
    matrices, up to ``cache_size`` of them. The default size 1 stores only the latest request.
    Only an identical request matrix reuses a stored response. Any other request, including a
    row subset or a reordering of a stored batch, evaluates the mapping and increases the model
    row count. When the store is full, a new request evicts the stored request that was used
    least recently. This rule is least-recently-used (LRU) eviction. Exact-matrix reuse is
    correct under the deterministic-mapping assumption, and a reused record always pairs its
    rows with the metadata of their own batch. In noisy mode the cache never reuses a response.
    Retention policy controls saved records separately from the live cache.
    """

    def __init__(
        self,
        response: Callable[[FloatArray], _ResponseParts],
        initial: FloatArray,
        fixed: np.ndarray,
        retention: Literal["none", "metrics", "all"],
        maximum_records: int | None,
        *,
        objective_width: int | None = None,
        noisy: bool = False,
        cache_size: int = 1,
    ) -> None:
        """Validate response retention and the cache size, and initialize the empty store.

        The constructor copies the fixed-coordinate reference design and stores an optional known
        objective width.
        An empty start (zero initial rows) has no fixed coordinate, so its reference row is a
        placeholder that :meth:`expand` always overwrites. Retained records and callback row
        totals remain separate from the stored responses. ``noisy`` True disables reuse.

        Parameters
        ----------
        response : Callable[[FloatArray], _ResponseParts]
            Full-design response callback returning mapped metric groups for the same sample rows.
        initial : FloatArray
            Initial design matrix with shape (n_starts, n_variables). Its first row supplies
            fixed-coordinate values.
        fixed : np.ndarray
            Boolean mask with shape (n_variables,). True identifies fixed coordinates.
        retention : {'none', 'metrics', 'all'}
            Response-history policy. Stored-response reuse remains available for deterministic
            callbacks under every policy.
        maximum_records : int | None
            Positive retained-record cap, or None for no cap.
        objective_width : int | None
            Optional known objective-column count. None learns the width from a response.
        noisy : bool
            When true, the cache disables identical-request reuse, because repeated observations
            can differ.
        cache_size : int, default=1
            Positive number of distinct request matrices whose responses the cache stores.

        Returns
        -------
        None
            The constructor initializes the reference design, optional objective width, empty
            store, empty history, and zero evaluated-row count.

        Raises
        ------
        ValueError
            ``retention`` is not a known policy, or ``maximum_records`` or ``cache_size`` is not
            a positive integer.
        """
        if retention not in ("none", "metrics", "all"):
            raise ValueError("response_retention must be none, metrics, or all")
        if maximum_records is not None and (
            isinstance(maximum_records, bool)
            or not isinstance(maximum_records, int)
            or maximum_records < 1
        ):
            raise ValueError("maximum_response_records must be a positive integer or None")
        if isinstance(cache_size, bool) or not isinstance(cache_size, int) or cache_size < 1:
            raise ValueError("response_cache_size must be a positive integer")
        self.response = response
        self.initial = initial[0].copy() if initial.shape[0] else np.zeros(fixed.shape[0])
        self.fixed = fixed
        self.noisy = noisy
        self.cache_size = cache_size
        # Stored responses keyed by the exact request matrix, least recently used first.
        self.store: OrderedDict[tuple[tuple[int, ...], bytes], ResponseRecord] = OrderedDict()
        # In all mode, a bounded queue keeps the newest maximum_records records; an append to a
        # full queue drops the oldest record in constant time. Metrics mode keeps two records.
        self.history: deque[ResponseRecord] = deque(
            maxlen=maximum_records if retention == "all" else None
        )
        self.retention = retention
        self.number_of_evaluations = 0
        self.responses_truncated = False
        self.mapper_widths: dict[str, int] = (
            {} if objective_width is None else {"objective": objective_width}
        )

    def expand(self, free_points: object) -> FloatArray:
        """Restore fixed coordinates for each free design row.

        The method copies the initial full design for each requested sample and replaces its free
        coordinates. This reconstruction keeps each fixed coordinate at the initial value.

        Parameters
        ----------
        free_points : object
            Free design coordinates, with samples in rows and coordinates in columns.

        Returns
        -------
        ndarray of shape (n_samples, n_dimensions)
            Full designs with fixed coordinates restored from the initial design.
        """
        free = as_points(free_points, dimension=int(np.count_nonzero(~self.fixed)))
        full = np.repeat(self.initial.reshape(1, -1), free.shape[0], axis=0)
        full[:, ~self.fixed] = free
        return full

    def evaluate(self, free_points: object, *, fresh: bool = False) -> ResponseRecord:
        """Evaluate a full mapped response, reusing a stored response for an identical request.

        The method returns the stored response when the free-coordinate matrix equals a stored
        request matrix exactly; equal values match, including positive and negative zero.
        Otherwise it evaluates and normalizes a new full response and stores it. When the store
        then holds more than ``cache_size`` requests, the least recently used request leaves it.
        Noisy mode and ``fresh=True`` always evaluate a new response. The method counts only
        uncached model rows and retains records under the none, metrics, or all policy. Metrics
        keeps the first and most recent records; a finite all-mode cap discards older records.

        Parameters
        ----------
        free_points : object
            Free design coordinates, with samples in rows and coordinates in columns.
        fresh : bool, default=False
            True requests an independent new observation even for an identical request.

        Returns
        -------
        ResponseRecord
            Expanded full designs, normalized performance and physical arrays,
            and optional metadata; a reused request returns the stored record itself.

        Notes
        -----
        The key of a request is its shape and the bytes of its values. ``as_points`` admits
        only finite float64 values. Two finite floats are equal exactly when their bits are
        equal, except for the two signed zeros, and adding 0.0 turns -0.0 into +0.0. Two
        requests therefore have the same key exactly when ``np.array_equal`` holds for them.
        """
        free = as_points(free_points, dimension=int(np.count_nonzero(~self.fixed)))
        key = (free.shape, (free + 0.0).tobytes())
        reusable = not (fresh or self.noisy)
        if reusable and key in self.store:
            self.store.move_to_end(key)
            return self.store[key]
        designs = self.expand(free)
        performance, physical, metadata = self.response(designs)
        record = ResponseRecord(designs, performance, physical, metadata)
        if not self.noisy:
            # A fresh observation replaces the stored response of the same request.
            self.store[key] = record
            self.store.move_to_end(key)
            if len(self.store) > self.cache_size:
                self.store.popitem(last=False)
        self.number_of_evaluations += designs.shape[0]
        if self.retention == "all":
            if len(self.history) == self.history.maxlen:
                # The append below drops the oldest retained record.
                self.responses_truncated = True
            self.history.append(record)
        elif self.retention == "metrics":
            if len(self.history) < 2:
                self.history.append(record)
            else:
                self.history[-1] = record
        return record


def _rejection_inequality_is_uninformative(
    cache: _ResponseCache,
    initial: FloatArray,
    bounds: Bounds,
    fixed: np.ndarray,
    inequality: Callable[[FloatArray, FloatArray], FloatArray | float] | None,
    equality: Callable[[FloatArray, FloatArray], FloatArray | float] | None,
    combined: _CombinedMapper | None,
    *,
    noisy: bool,
    evaluation_budget: EvaluationBudget | None,
) -> bool:
    """Decide whether the rejection inequality is the only, and a constant, solver constraint.

    The function returns True when all of these conditions hold:

    1. The mode is deterministic (``noisy`` False), so the start response can be reused.
    2. The run has one start, strictly inside the bounds of every free coordinate.
    3. An evaluation budget, if any, admits at least one row, so the solver evaluates the start.
    4. The start response is not rejected (no raw ``+inf``).
    5. The mapped inequality and equality residuals of the start have zero columns, so the
       rejection column is the only constraint.

    To check conditions 4 and 5, the function observes the start once through the response
    cache. The solver's first request is that same design, so the cache reuses the response, and
    the check adds no model row to the run.

    Parameters
    ----------
    cache : _ResponseCache
        Shared response cache of the workflow.
    initial : FloatArray
        Full start designs, shape (n_starts, n_variables).
    bounds : Bounds
        Full design bounds.
    fixed : np.ndarray
        Fixed-coordinate mask, shape (n_variables,).
    inequality, equality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Residual mappers of the workflow.
    combined : _CombinedMapper | None
        Combined residual mapper of the workflow, or None.
    noisy : bool
        True when every request needs a fresh observation.
    evaluation_budget : EvaluationBudget | None
        Optional row cap of the solver callbacks.

    Returns
    -------
    bool
        True when the workflow can give the solver no constraint source.

    Notes
    -----
    The rejection column is +1 for a rejected row and -1 otherwise. Near an accepted interior
    start it is the constant -1, so it carries no information. A gradient solver still estimates
    its derivatives by finite differences at every iterate, and the response cache reuses only
    an identical stored request, so those probes cost model rows. Without the column, a row that
    the model rejects during the solve is seen only through the objective placeholder 1. The
    final qualification of the returned design still reads its raw response and reports
    REJECTED_DESIGN with the objective ``+inf``. A start on a bound is excluded, because a
    projected or bound-aware probe can leave the reused start.
    """
    if noisy or initial.shape[0] != 1:
        return False
    budget = None if evaluation_budget is None else evaluation_budget.total
    if budget is not None and budget < 1:
        return False
    free_start = initial[0, ~fixed]
    if not np.all((bounds.lower[~fixed] < free_start) & (free_start < bounds.upper[~fixed])):
        return False
    start = cache.evaluate(free_start.reshape(1, -1))
    if bool(_rejected_rows(start)[0]):
        return False
    start_inequality, start_equality = _constraint_values(
        cache, start, inequality, equality, combined
    )
    return bool(start_inequality.shape[1] == 1 and start_equality.shape[1] == 0)


def _check_constraint_mappers(
    inequality: Callable[[FloatArray, FloatArray], FloatArray | float] | None,
    equality: Callable[[FloatArray, FloatArray], FloatArray | float] | None,
    combined: _CombinedMapper | None,
) -> None:
    """Reject a combined constraint mapper together with a separate one, before model work.

    A combined mapper returns both residual groups. A separate mapper next to it would be an
    unused input or a second source of the same group, so the mix is an input error.

    Parameters
    ----------
    inequality, equality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Separate residual mappers, or None.
    combined : _CombinedMapper | None
        Combined residual mapper, or None.

    Returns
    -------
    None
        The function returns normally for an accepted combination.

    Raises
    ------
    ValueError
        ``combined`` is given together with ``inequality`` or ``equality``.
    """
    if combined is not None and (inequality is not None or equality is not None):
        raise ValueError(
            "combined constraint mappers cannot be mixed with separate inequality or equality "
            "mappers."
        )


def _mapped_constraints(
    cache: _ResponseCache,
    inequality: Callable[[FloatArray, FloatArray], FloatArray | float] | None,
    equality: Callable[[FloatArray, FloatArray], FloatArray | float] | None,
    combined: _CombinedMapper | None = None,
) -> NonlinearConstraints:
    """Map raw responses to inequality and equality constraint arrays.

    The function always appends a row-wide rejection inequality, even when no mapper applies.
    Its positive value rejects raw positive infinity independently of mapper choices.
    The combined callback uses the same cached mapping response as the objective.

    The rejection column is +1 for a rejected row and -1 otherwise, so it is the last
    inequality column of every constraint evaluation.

    Parameters
    ----------
    cache : _ResponseCache
        Shared response cache of the workflow.
    inequality, equality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Mappers ``(performance, physical_feasibility) -> residuals``, or None.
    combined : _CombinedMapper | None
        Mapper ``(performance, physical_feasibility) -> (inequality, equality)``, or None. It
        excludes the separate mappers.

    Returns
    -------
    NonlinearConstraints
        Constraint source with one combined callback.
    """

    def combined_constraints(points: FloatArray) -> tuple[FloatArray | float, FloatArray | float]:
        """Evaluate and concatenate the configured constraint groups.

        The function evaluates the shared response and applies each supplied residual mapper.
        For an absent group, it returns a zero-column matrix with the requested sample count.

        Parameters
        ----------
        points : FloatArray
            Design points with one sample per row to evaluate.

        Returns
        -------
        tuple[FloatArray | float, FloatArray | float]
            Inequality and equality outputs mapped from the cached response;
            absent groups are empty matrices with one sample per row.
        """
        return _constraint_values(cache, cache.evaluate(points), inequality, equality, combined)

    return NonlinearConstraints(combined=combined_constraints)


def _constraint_values(
    cache: _ResponseCache,
    response: ResponseRecord,
    inequality: Callable[[FloatArray, FloatArray], FloatArray | float] | None,
    equality: Callable[[FloatArray, FloatArray], FloatArray | float] | None,
    combined: _CombinedMapper | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Map one response record to finite solver inequality and equality residuals.

    The function applies each supplied residual mapper to the usable rows of ``response`` and
    appends the unweighted rejection column: +1 for a rejected row and -1 otherwise. An absent
    group is a zero-column matrix with one row per response row. A combined mapper runs once
    and supplies both groups (:func:`_combined_values`); each group then passes the checks and
    placeholders of its separate mapper.

    Parameters
    ----------
    cache : _ResponseCache
        Shared response cache; it records the output width of each mapped callback.
    response : ResponseRecord
        Mapping response whose rows the residuals describe.
    inequality, equality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Mappers ``(performance, physical_feasibility) -> residuals``, or None.
    combined : _CombinedMapper | None
        Mapper ``(performance, physical_feasibility) -> (inequality, equality)``, or None. It
        excludes the separate mappers (see :func:`_check_constraint_mappers`).

    Returns
    -------
    inequality, equality : numpy.ndarray
        Finite residual matrices with one row per response row. The last inequality column is
        the rejection signal.
    """
    rows = response.designs.shape[0]
    if combined is not None:
        inequality_values, equality_values = _combined_values(cache, response, combined)
    else:
        inequality_values = (
            np.empty((rows, 0))
            if inequality is None
            else _mapped_values(cache, response, inequality, "inequality")
        )
        equality_values = (
            np.empty((rows, 0))
            if equality is None
            else _mapped_values(cache, response, equality, "equality")
        )
    rejection = np.where(_rejected_rows(response), 1.0, -1.0).reshape(-1, 1)
    return np.hstack((inequality_values, rejection)), equality_values


def _combined_values(
    cache: _ResponseCache, response: ResponseRecord, combined: _CombinedMapper
) -> tuple[FloatArray, FloatArray]:
    """Map one response record to both residual groups with one combined mapper call.

    The function calls ``combined`` once with the usable rows of ``response``. When no row is
    usable and both group widths are known, it calls nothing. While a width is unknown, it calls
    the mapper with zero-row matrices, so that one call learns both widths. ``None`` or an empty
    vector is an absent group with zero columns. Each group then passes the same checks and
    placeholders as a separate mapper of its kind (:func:`_solver_values`).

    Parameters
    ----------
    cache : _ResponseCache
        Shared response cache; it records the inequality and equality output widths.
    response : ResponseRecord
        Mapping response whose rows the residuals describe.
    combined : _CombinedMapper
        Mapper ``(performance, physical_feasibility) -> (inequality, equality)``.

    Returns
    -------
    inequality, equality : numpy.ndarray
        Finite residual matrices with one row per response row, without the rejection column.

    Raises
    ------
    ValueError
        The mapper does not return a pair, or a group violates the rules of its kind.
    """
    usable = ~_rejected_rows(response)
    count = int(np.count_nonzero(usable))
    widths = (cache.mapper_widths.get("inequality"), cache.mapper_widths.get("equality"))
    outputs: tuple[object, object]
    if count == 0 and widths[0] is not None and widths[1] is not None:
        outputs = (np.empty((0, widths[0])), np.empty((0, widths[1])))
    else:
        returned = combined(response.performance[usable], response.physical_feasibility[usable])
        if not isinstance(returned, tuple) or len(returned) != 2:
            raise ValueError(
                "mapped combined constraints must return an (inequality, equality) pair."
            )
        outputs = returned
    groups = tuple(
        np.empty((count, 0)) if _is_absent_group(output, kind) else output
        for output, kind in zip(outputs, ("inequality", "equality"), strict=True)
    )
    return (
        _solver_values(cache, response, groups[0], "inequality"),
        _solver_values(cache, response, groups[1], "equality"),
    )


def _is_absent_group(output: object, callback_kind: str) -> bool:
    """Return whether one group of a combined mapper output is absent.

    Parameters
    ----------
    output : object
        One returned group: None, a scalar, a vector, or a matrix.
    callback_kind : str
        Group name, ``"inequality"`` or ``"equality"``, used in error messages.

    Returns
    -------
    bool
        True for None or a one-dimensional value without entries.
    """
    if output is None:
        return True
    values = as_float_array(output, name=f"mapped {callback_kind}")
    return bool(values.ndim == 1 and values.size == 0)


def _rejected_rows(response: ResponseRecord) -> np.ndarray:
    """Identify explicit model rejection independently of derived mapper values.

    Positive infinity in performance or physical feasibility measures rejects the design.
    Negative infinity remains inactive requirement evidence and does not reject the row.

    Parameters
    ----------
    response : ResponseRecord
        Mapping response with ``performance`` and ``physical_feasibility`` matrices.

    Returns
    -------
    np.ndarray
        Boolean mask, one entry per response row; True marks an explicit model rejection.
    """
    return np.any(np.isposinf(response.performance), axis=1) | np.any(
        np.isposinf(response.physical_feasibility), axis=1
    )


def _mapped_values(
    cache: _ResponseCache,
    response: ResponseRecord,
    mapper: Callable[[FloatArray, FloatArray], FloatArray | float],
    callback_kind: Literal["objective", "inequality", "equality"],
) -> FloatArray:
    """Derive finite solver values from nonrejected response rows.

    The function evaluates the mapper only on usable rows. The performance score has one output
    column. The function infers any mapper's unknown output width from an empty batch.
    Rejected rows use the objective placeholder one and the inequality and equality
    placeholder zero. The separate rejection inequality, +1 for a rejected row, remains
    authoritative, so a zero residual placeholder never makes a rejected row feasible.

    The function allows inactive negative infinity only in inequalities, and only in a usable
    row whose raw performance or physical response contains negative infinity. This is the
    row-level provenance rule: an inequality is inactive only when the model reports an
    inactive requirement. A negative infinity that a mapper derives from finite measures, for
    example through ``log(0)``, is invalid arithmetic. Treating it as satisfied would accept a
    constraint that was never evaluated. Any other nonfinite mapper result is an error rather
    than a model rejection signal.

    Inequality values pass through ``finite_solver_residuals``, which replaces negative
    infinity with -1, so every returned value is finite.

    Parameters
    ----------
    cache : _ResponseCache
        Shared response cache; it records the output width of each mapped callback.
    response : ResponseRecord
        Mapping response of the requested design rows.
    mapper : Callable[[FloatArray, FloatArray], FloatArray | float]
        Mapper ``(performance, physical_feasibility) -> values`` for usable rows.
    callback_kind : {"objective", "inequality", "equality"}
        Solver callback kind of the mapped values.

    Returns
    -------
    FloatArray
        Finite values, shape (n_rows, n_columns). Objective values have at least one column.

    Raises
    ------
    ValueError
        The mapper output does not have one row per usable design, or it changes its width.
        The mapper output holds a value that the callback kind does not allow, including an
        inequality negative infinity without a raw negative infinity in the same row.
    """
    usable = ~_rejected_rows(response)
    width = cache.mapper_widths.get(callback_kind)
    if not np.any(usable) and width is not None:
        # A known width needs no mapper call for a batch without usable rows.
        output: object = np.empty((0, width))
    else:
        output = mapper(response.performance[usable], response.physical_feasibility[usable])
    return _solver_values(cache, response, output, callback_kind)


def _solver_values(
    cache: _ResponseCache,
    response: ResponseRecord,
    output: object,
    callback_kind: Literal["objective", "inequality", "equality"],
) -> FloatArray:
    """Check a mapper output for the usable rows of a response and add the rejected rows.

    This is the one rule set of the mapped values, for separate mappers
    (:func:`_mapped_values`) and for each group of a combined mapper (:func:`_combined_values`).
    The output must have one row per usable row of ``response`` and keep the width that the
    cache records for ``callback_kind``. A first output records that width. Objective values and
    equality residuals must be finite. Inequality residuals may hold negative infinity only in a
    row whose raw response holds negative infinity; ``finite_solver_residuals`` then turns it into
    -1. Rejected rows get the objective placeholder 1 or the residual placeholder 0.

    Parameters
    ----------
    cache : _ResponseCache
        Shared response cache; it records the output width of each mapped callback.
    response : ResponseRecord
        Mapping response of the requested design rows.
    output : object
        Mapper output for the usable rows: a scalar, a vector, or a matrix.
    callback_kind : {"objective", "inequality", "equality"}
        Solver callback kind of the mapped values.

    Returns
    -------
    FloatArray
        Finite values, shape (n_rows, n_columns). Objective values have at least one column.

    Raises
    ------
    ValueError
        The output does not have one row per usable design, or it changes its width.
        The output holds a value that the callback kind does not allow, including an
        inequality negative infinity without a raw negative infinity in the same row.
    """
    usable = ~_rejected_rows(response)
    count = int(np.count_nonzero(usable))
    width = cache.mapper_widths.get(callback_kind)
    values = as_float_array(output, name=f"mapped {callback_kind}")
    if values.ndim == 0 and count in (0, 1):
        values = np.full((count, 1), float(values))
    elif values.ndim == 1:
        if count == 0 and values.size == 0:
            values = values.reshape(0, 1) if callback_kind == "objective" else values.reshape(0, 0)
        elif count == 1:
            values = values.reshape(1, -1)
        elif values.size == count:
            values = values.reshape(count, 1)
    if values.ndim != 2 or values.shape[0] != count:
        raise ValueError(f"mapped {callback_kind} must return one row per usable design.")
    if callback_kind == "objective" and values.shape[1] == 0:
        raise ValueError("mapped objective must contain at least one output column.")
    if (
        np.any(np.isnan(values))
        or np.any(np.isposinf(values))
        or (callback_kind != "inequality" and np.any(np.isneginf(values)))
    ):
        raise ValueError(f"mapped {callback_kind} must return finite values for usable designs.")
    if callback_kind == "inequality":
        # Row-level provenance: a mapped -inf needs a raw -inf response in the same row.
        raw_inactive = np.any(np.isneginf(response.performance[usable]), axis=1) | np.any(
            np.isneginf(response.physical_feasibility[usable]), axis=1
        )
        if np.any(np.any(np.isneginf(values), axis=1) & ~raw_inactive):
            raise ValueError("mapped inequality -inf requires a raw -inf response in the same row")
    if width is not None and values.shape[1] != width:
        raise ValueError(f"mapped {callback_kind} must preserve its declared output width.")
    cache.mapper_widths[callback_kind] = values.shape[1]
    if callback_kind == "inequality":
        values = finite_solver_residuals(values)
    # Rejected rows: objective placeholder 1 and residual placeholder 0.
    result = np.full((len(usable), values.shape[1]), 1.0 if callback_kind == "objective" else 0.0)
    result[usable] = values
    return result


def _qualify_rejection_evidence(
    cache: _ResponseCache,
    result: OptimizationResult,
    *,
    physical_feasibility_check: bool = False,
) -> tuple[OptimizationResult, ResponseRecord | None]:
    """Keep explicit rejection and physical requirements authoritative in deterministic mode.

    Ordinary routes already qualify their final domain and mapped constraints through callback
    accounting, but with the solver tolerance. This function rechecks the selected observation of
    the returned design independently of solver completion flags:

    - A Bayesian result identifies its selected observation by index. The function reads its
      residuals in ``selected_constraints`` and does not evaluate the model again.
    - Another result uses the response of the returned design. The cache reuses that response
      when a stored request is exactly that design. Otherwise the deterministic mapping is
      observed once more.

    The function inspects the unweighted rejection column independently of a Bayesian tolerance
    override. With ``physical_feasibility_check`` (performance score), it also requires every raw
    physical deficit to be at most zero, the requirement label of ``deficit_to_label_score``. A
    Bayesian observation stores weighted residuals of the usable rows; their signs equal the raw
    deficit signs, because the weights are positive and ``-inf`` maps to -1. A rejected Bayesian row
    holds the residual placeholder 0, so only its rejection column is positive.

    Parameters
    ----------
    cache : _ResponseCache
        Shared response cache of the workflow.
    result : OptimizationResult
        Accounted solver result.
    physical_feasibility_check : bool, default=False
        True requires every raw physical deficit of the selected observation to be at most
        zero. Only ``optimize_performance_score`` enables it.

    Returns
    -------
    result : OptimizationResult
        ``result`` unchanged, or a qualified copy with ``feasible`` and ``success`` False. A
        raw ``+inf`` rejection gives the status REJECTED_DESIGN and ``objective_value``
        positive infinity, even for a Bayesian copy, whose index and point still identify the
        observation. A positive raw physical deficit gives FINAL_FEASIBILITY_FAILED and keeps
        the objective. ``solver_status`` keeps the termination of the solver run.
    record : ResponseRecord | None
        Mapping record that qualified the returned design, or None for a Bayesian result.
    """
    record: ResponseRecord | None = None
    if isinstance(result, BayesianOptimizationResult):
        if result.selected_observation_index is None:
            # The budget denied the initial batch, so no observation exists to qualify.
            return result, None
        selected = result.selected_constraints.inequality[0]
        rejected = bool(selected[-1] > 0.0)
        physical_violated = bool(np.any(selected[:-1] > 0.0))
    else:
        record = cache.evaluate(result.point.reshape(1, -1))
        rejected = bool(_rejected_rows(record)[0])
        physical_violated = bool(np.any(record.physical_feasibility[0] > 0.0))
    if rejected:
        # A rejected design has no objective value; the solver value is a finite placeholder.
        qualified = _withdraw_success(
            result,
            "The selected model observation explicitly rejects the design.",
            status=OptimizationStatus.REJECTED_DESIGN,
            objective_value=np.inf,
        )
        return qualified, record
    if physical_feasibility_check and physical_violated:
        qualified = _withdraw_success(
            result,
            "The selected observation violates a physical-feasibility requirement.",
            status=OptimizationStatus.FINAL_FEASIBILITY_FAILED,
            objective_value=result.objective_value,
        )
        return qualified, record
    return result, record


def _explicit_constraint_tolerance(constraint_tolerance: float | None) -> float | None:
    """Validate an explicit final-observation tolerance; keep None for the solver default.

    Parameters
    ----------
    constraint_tolerance : float | None
        Caller value of ``constraint_tolerance``.

    Returns
    -------
    float | None
        The value as a finite nonnegative float, or None when the caller supplied None.

    Raises
    ------
    ValueError
        The value is negative, not finite, or not one real scalar.
    """
    if constraint_tolerance is None:
        return None
    tolerance = _as_real_scalar(constraint_tolerance, name="constraint_tolerance")
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("constraint_tolerance must be finite and nonnegative.")
    return tolerance


def _final_constraint_tolerance(
    explicit_tolerance: float | None,
    result: OptimizationResult | MultiobjectiveOptimizationResult,
    problem: OptimizationProblem,
) -> float:
    """Return the residual tolerance of the final noisy-observation check.

    Parameters
    ----------
    explicit_tolerance : float | None
        Validated caller tolerance, or None for the solver's tolerance.
    result : OptimizationResult | MultiobjectiveOptimizationResult
        Solver result. A result that records ``constraint_tolerance``, such as a Bayesian
        result with an override, states the tolerance of its feasibility verdict.
    problem : OptimizationProblem
        Free-coordinate problem that the solver received.

    Returns
    -------
    float
        The explicit tolerance. Without it, the tolerance that the result records. Without
        that, ``problem.constraint_tolerance``, the constraint-source tolerance that the other
        solver verdicts use (1e-6 for the workflow's mapped constraints).

    Notes
    -----
    The solver verdict and the final observation then judge residuals with one tolerance, so a
    stricter default cannot reject a residual that the solver accepts.
    """
    if explicit_tolerance is not None:
        return explicit_tolerance
    recorded = getattr(result, "constraint_tolerance", None)
    if recorded is not None:
        return float(recorded)
    return problem.constraint_tolerance


def _qualify_noisy_final_observation(
    result: OptimizationResult,
    final_evaluation: ResponseRecord,
    final_objective: float,
    final_constraints: tuple[FloatArray, FloatArray],
    *,
    constraint_tolerance: float,
    physical_feasibility_check: bool,
    objective_threshold: float | None,
) -> OptimizationResult:
    """Qualify a solver result with one fresh final observation of its returned design.

    The function combines two checks of the returned design. The solver's own verdict,
    ``result.feasible``, covers every requirement the solver received with the solver's tolerance,
    including bounds, linear constraints, and integer variables. The final observation check
    requires:

    - no raw ``+inf`` rejection (otherwise status REJECTED_DESIGN);
    - mapped inequality residuals and mapped equality magnitudes at most
      ``constraint_tolerance`` (otherwise status FINAL_FEASIBILITY_FAILED);
    - with ``physical_feasibility_check``, every raw physical deficit at most zero (otherwise
      status FINAL_FEASIBILITY_FAILED).

    A failed final check sets ``feasible`` and ``success`` False. A passing final check keeps the
    solver verdict: True, False, or None when the solver gave none, because requirements that
    only the solver sees stay unverified. The solver verdict also describes the solver's own
    noisy observation, so a design whose solver observation failed stays infeasible:
    ``feasible`` is True only when every check passes. An ``OBJECTIVE_THRESHOLD`` stop is
    rechecked against the final objective; a failed recheck sets ``success`` False and the
    status FINAL_OBJECTIVE_THRESHOLD_FAILED.
    ``solver_status`` keeps the termination of the solver run in every case.

    Parameters
    ----------
    result : OptimizationResult
        Accounted solver result.
    final_evaluation : ResponseRecord
        Fresh one-row observation of the returned design.
    final_objective : float
        Solver-scale objective of that observation; positive infinity when it is rejected.
    final_constraints : tuple[FloatArray, FloatArray]
        Mapped inequality residuals with the rejection column last, and mapped equality
        residuals, of that observation.
    constraint_tolerance : float
        Finite nonnegative residual allowance of the final check.
    physical_feasibility_check : bool
        True requires every raw physical deficit to be at most zero.
    objective_threshold : float | None
        Objective target of an ``OBJECTIVE_THRESHOLD`` stop, or None when unavailable.

    Returns
    -------
    OptimizationResult
        Qualified copy. A non-Bayesian copy reports ``final_objective`` in ``objective_value``.
        A Bayesian copy keeps the objective of its selected observation, except that a rejected
        design reports positive infinity; status and objective change in one construction.
    """
    inequality, equality = final_constraints
    rejected = bool(_rejected_rows(final_evaluation)[0])
    # The last inequality column is the rejection signal; the rejection check owns it.
    residuals_violated = bool(
        np.any(inequality[:, :-1] > constraint_tolerance)
        or np.any(np.abs(equality) > constraint_tolerance)
    )
    physical_violated = physical_feasibility_check and bool(
        np.any(final_evaluation.physical_feasibility[0] > 0.0)
    )
    # A Bayesian record identifies its selected observation, so it keeps that objective. A
    # rejected design has no objective value, so every copy then reports final_objective, +inf.
    keeps_observation_objective = isinstance(result, BayesianOptimizationResult) and not rejected
    objective_value = result.objective_value if keeps_observation_objective else final_objective
    failure: tuple[OptimizationStatus, str] | None = None
    if rejected:
        failure = (
            OptimizationStatus.REJECTED_DESIGN,
            "The final model observation explicitly rejects the design.",
        )
    elif physical_violated:
        failure = (
            OptimizationStatus.FINAL_FEASIBILITY_FAILED,
            "The final observation violates a physical-feasibility requirement.",
        )
    elif residuals_violated:
        failure = (
            OptimizationStatus.FINAL_FEASIBILITY_FAILED,
            "The final observation violates a mapped constraint.",
        )
    elif (
        result.status is OptimizationStatus.OBJECTIVE_THRESHOLD
        and objective_threshold is not None
        and final_objective > objective_threshold
    ):
        failure = (
            OptimizationStatus.FINAL_OBJECTIVE_THRESHOLD_FAILED,
            "The final observation does not reach the objective threshold.",
        )
    if failure is None:
        return replace(result, objective_value=objective_value)
    status, message = failure
    return _withdraw_success(result, message, status=status, objective_value=objective_value)


def _withdraw_success(
    result: OptimizationResult,
    message: str,
    *,
    status: OptimizationStatus,
    objective_value: float,
) -> OptimizationResult:
    """Return a copy of a solver result whose final qualification failed.

    The function clears ``success``, reports the failed qualification in ``status``, and replaces
    the message and the objective in one construction. REJECTED_DESIGN and
    FINAL_FEASIBILITY_FAILED also set ``feasible`` False; FINAL_OBJECTIVE_THRESHOLD_FAILED keeps
    the feasibility verdict. ``solver_status`` keeps the termination of the solver run, for
    example CONVERGED or MAX_ITERATIONS. The qualification describes the returned design, not
    the run, so no evidence of the run is lost. A Bayesian copy also sets
    ``useful_completion`` False. One construction matters for a Bayesian copy: its record accepts
    the objective positive infinity only together with the status REJECTED_DESIGN.

    Parameters
    ----------
    result : OptimizationResult
        Accounted solver result.
    message : str
        Explanation of the failed check.
    status : OptimizationStatus
        REJECTED_DESIGN, FINAL_FEASIBILITY_FAILED, or FINAL_OBJECTIVE_THRESHOLD_FAILED.
    objective_value : float
        Reported objective of the qualified copy: positive infinity for a rejected design.

    Returns
    -------
    OptimizationResult
        Qualified copy.
    """
    feasibility_failed = status in (
        OptimizationStatus.REJECTED_DESIGN,
        OptimizationStatus.FINAL_FEASIBILITY_FAILED,
    )
    feasible = False if feasibility_failed else result.feasible
    if isinstance(result, BayesianOptimizationResult):
        return replace(
            result,
            feasible=feasible,
            success=False,
            status=status,
            message=message,
            objective_value=objective_value,
            useful_completion=False,
        )
    return replace(
        result,
        feasible=feasible,
        success=False,
        status=status,
        message=message,
        objective_value=objective_value,
    )


def _final_objective(
    problem: OptimizationProblem,
    result: OptimizationResult,
    objective_values: FloatArray,
    final_constraints: tuple[FloatArray, FloatArray],
) -> float:
    """Return the solver-scale objective of a final observation.

    The function applies the merit policy that the solver result records
    (``result.evaluation_options``) to the mapped objective and constraint values of the
    observation. The returned value then has the meaning of ``result.objective_value``: the same
    scalarization of several objective columns and the same constraint terms. A one-column objective
    with the default policy is the mapped value itself. The callbacks of the evaluated problem
    return the stored values, so this adds no model work.

    Parameters
    ----------
    problem : OptimizationProblem
        Free-coordinate problem of the workflow.
    result : OptimizationResult
        Accounted solver result whose returned design was observed.
    objective_values : FloatArray
        Mapped objective columns of the observation, shape (1, n_objectives).
    final_constraints : tuple[FloatArray, FloatArray]
        Mapped inequality and equality residuals of the observation.

    Returns
    -------
    float
        Scalar merit of the observation at ``result.point``.
    """
    values = _solver_objective(objective_values)
    inequality, equality = final_constraints
    observed = replace(
        problem,
        objective=lambda _points: values,
        constraints=NonlinearConstraints(combined=lambda _points: (inequality, equality)),
        evaluation_budget=None,
    )
    return ObjectiveEvaluator(observed, result.evaluation_options).scalar(result.point)


def _objective_threshold(result: OptimizationResult, options: SolverOptions | None) -> float | None:
    """Return the objective target of an objective-threshold stop, when one is known.

    Parameters
    ----------
    result : OptimizationResult
        Solver result; a Bayesian result stores its effective ``objective_threshold``.
    options : SolverOptions | None
        Solver options; the options of sampling, differential evolution, particle swarm, and
        the genetic algorithm store ``objective_threshold``.

    Returns
    -------
    float | None
        The objective target, or None when neither record defines one.
    """
    threshold = getattr(result, "objective_threshold", None)
    if threshold is None:
        threshold = getattr(options, "objective_threshold", None)
    return None if threshold is None else float(threshold)


def _solver_objective(values: FloatArray) -> FloatArray:
    """Return mapped objective columns in the form that the solver objective callback returns.

    Parameters
    ----------
    values : FloatArray
        Mapped objective values, shape (n_samples, n_objectives).

    Returns
    -------
    FloatArray
        Shape (n_samples,) for one objective column, otherwise the input matrix.
    """
    return values[:, 0] if values.shape[1] == 1 else values


def _workflow_inputs(
    initial_design: object,
    lower: object,
    upper: object,
    fixed_variables: object | None,
) -> tuple[FloatArray, Bounds, np.ndarray]:
    """Validate and return the initial design, full bounds, and the fixed-coordinate mask.

    The function requires one initial design or an empty start, a matching boolean fixed mask, and
    at least one free coordinate. It accepts bounds for the full design or only its free
    coordinates, then requires the initial design inside full bounds. Free-only bounds fix the other
    full-coordinate limits at their initial values.

    An empty start has no rows. Population, sampling, and Bayesian solvers generate their own
    starts, so a supplied design would only add an arbitrary member to the search. The design
    width then comes from the bounds, which must cover every variable and be ordered. No
    variable can be fixed, because an empty start supplies no fixed value.

    Parameters
    ----------
    initial_design : object
        One full design, shape (n_variables,) or (1, n_variables), or an empty start with zero
        entries, for example ``np.empty((0, n_variables))`` or ``[]``.
    lower, upper : object
        Bounds of every variable or of the free variables only. An empty start requires bounds
        of every variable.
    fixed_variables : object | None
        Boolean mask, shape (n_variables,), or None for no fixed variable.

    Returns
    -------
    initial : FloatArray
        Initial design, shape (1, n_variables), or shape (0, n_variables) for an empty start.
    bounds : Bounds
        Full bounds that contain ``initial``.
    fixed : np.ndarray
        Boolean fixed-coordinate mask, shape (n_variables,).

    Raises
    ------
    TypeError
        The mask is not one boolean per variable.
    ValueError
        There is more than one initial design, or every variable is fixed. An empty start has
        fixed variables or bounds that do not cover every variable. The bounds have another
        length, or the initial design lies outside the bounds.
    """
    initial = as_points(initial_design, name="initial_design")
    if initial.size == 0:
        # Empty start: the full bounds define the design width.
        lower_values = as_float_array(lower, name="lower").reshape(-1)
        upper_values = as_float_array(upper, name="upper").reshape(-1)
        width = initial.shape[1] if initial.shape[1] else lower_values.size
        if lower_values.size != width or upper_values.size != width or width == 0:
            raise ValueError("an empty initial design requires bounds for every variable.")
        if fixed_variables is not None and np.any(np.asarray(fixed_variables)):
            raise ValueError("fixed variables require an initial design containing their values.")
        initial = np.empty((0, width))
    elif initial.shape[0] != 1:
        raise ValueError("mapped optimization requires one initial design or an empty start.")
    dimension = initial.shape[1]
    fixed = (
        np.zeros(dimension, dtype=bool) if fixed_variables is None else np.asarray(fixed_variables)
    )
    if fixed.shape != (dimension,) or fixed.dtype != np.bool_:
        raise TypeError("fixed_variables must be one boolean per design variable.")
    if np.all(fixed):
        raise ValueError("at least one design variable must remain free.")
    lower_values = as_float_array(lower, name="lower").reshape(-1)
    upper_values = as_float_array(upper, name="upper").reshape(-1)
    free_count = int(np.count_nonzero(~fixed))
    if lower_values.size == dimension and upper_values.size == dimension:
        bounds = Bounds(lower_values, upper_values)
    elif lower_values.size == free_count and upper_values.size == free_count:
        full_lower = initial[0].copy()
        full_upper = initial[0].copy()
        full_lower[~fixed] = lower_values
        full_upper[~fixed] = upper_values
        bounds = Bounds(full_lower, full_upper)
    else:
        raise ValueError(
            "bounds must contain either every variable or only the non-fixed variables."
        )
    if not bool(np.all(bounds.contains(initial))):
        raise ValueError("initial_design must lie inside the supplied bounds.")
    return initial, bounds, fixed


def _deficit_score(deficits: FloatArray, weight: object) -> FloatArray:
    """Aggregate positive normalized deficits into one score per sample.

    The function returns the default weighted deficit score and requires at least one performance
    requirement.
    Satisfied and violated rows use the shared core deficit scoring rules.

    Parameters
    ----------
    deficits : FloatArray
        Signed requirement deficits, shape (n_samples, n_requirements) with n_requirements >= 1.
    weight : object
        Positive finite scalar weight or one weight per requirement.

    Returns
    -------
    FloatArray
        Score per row from :func:`designoptpy.core.evaluation.deficit_to_label_score`, shape
        (n_samples,): nonpositive when every requirement holds, positive for a violation, and
        positive infinity for an explicit rejection. The workflow minimizes this score.

    Raises
    ------
    ValueError
        The weights are invalid or there is no requirement column.
    """
    weights = _weights(weight, deficits.shape[1])
    if deficits.shape[1] == 0:
        raise ValueError("performance deficits must contain at least one requirement")
    _, scores = deficit_to_label_score(deficits, weights)
    return scores


def _weights(value: object, size: int) -> FloatArray:
    """Broadcast and validate finite positive objective aggregation weights.

    The function broadcasts one finite positive weight or validates one such value per requested
    output column. Positive weights preserve the residual sign and therefore preserve the
    feasibility convention.

    Parameters
    ----------
    value : object
        Scalar weight or one weight per column.
    size : int
        Number of columns.

    Returns
    -------
    FloatArray
        Positive finite weights, shape (size,).

    Raises
    ------
    ValueError
        A weight is not positive and finite, or a vector has another length.
    """
    weights = as_float_array(value, name="weight").reshape(-1)
    if weights.size == 1:
        weights = np.full(size, weights[0])
    if weights.size != size or np.any(weights <= 0.0) or not np.all(np.isfinite(weights)):
        raise ValueError("deficit weights must be positive finite scalars or matching vectors.")
    return weights
