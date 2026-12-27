# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Optimize quantities derived from the responses of a bottom-up mapping.

A bottom-up mapping (:class:`designoptpy.core.BottomUpMapping`) computes model responses from
full design rows: performance measures and physical feasibility measures, one row per design. A
design evaluator (:class:`designoptpy.core.DesignEvaluator`) returns deficits instead. A deficit
is a signed requirement residual: a positive value violates its requirement, and a negative value
is a satisfaction margin. A mapper is a user function of ``(performance, physical_feasibility)``
that returns objective columns or constraint residual columns. The workflows build a solver
problem from the mappers and solve it with :func:`~designoptpy.point.solve`.

Feasible refers to the constraints of the solver problem, as :mod:`designoptpy.point.problem`
defines it, not to physical feasibility.

Fixed coordinates
-----------------
The solver varies only the free design coordinates. Before each mapping call, the workflow
restores the fixed coordinates from the initial design. Example: for ``initial_design=[2, 5, 7]``
and ``fixed_variables=[False, True, False]``, the bounds ``lower=[0, 3]`` and ``upper=[4, 9]``
apply to coordinates 0 and 2. Coordinate 1 stays at 5, so both of its full bounds are 5. The
mapping receives full designs.

Model rejection
---------------
A raw ``+inf`` in a performance or physical feasibility response rejects its design row. The
mappers receive only the usable (not rejected) rows. A rejected row gets the finite placeholders
objective 1 and residual 0, and a rejection inequality: +1 for a rejected row and -1 otherwise,
appended as the last inequality column. The rejection inequality keeps a rejected row infeasible,
whatever its placeholders are. The partial responses of a rejected row are not trusted, so all
rejected rows rank equally in a solver that ranks infeasible rows by summed violation. A raw
``-inf`` marks an inactive requirement and does not reject the row. An inequality mapper may
return ``-inf`` only in a row whose raw response holds ``-inf``; this is the row-level provenance
rule. A ``-inf`` that a mapper derives from finite values, for example through ``log(0)``, is
invalid arithmetic, and the workflow raises an error instead of accepting a constraint that was
never evaluated. Every other nonfinite mapper value is an error too.

Response cache
--------------
The objective and constraint callbacks of the solver share one response cache. The cache stores
the responses of the latest distinct free-coordinate request matrices, and only a request with
exactly a stored matrix reuses its response. A row subset of a stored batch is a new request, so
a reused response never pairs a row with the metadata of another batch. Reuse assumes a
deterministic mapping. Noisy mode (``noisy_repeat_evaluations=True``) disables reuse, because
two observations of one design can differ. Response retention, which keeps records for later
inspection, is independent of the cache.

Final qualification
-------------------
After the solve, the workflow qualifies the returned design with one model observation of it,
independently of the completion flags of the solver. The qualification describes the returned
design, not the solver run.

- Deterministic mode uses the selected observation: a stored response of exactly the returned
  design, or one more observation of it. A Bayesian result identifies its selected observation
  by index and needs no model row. The check catches a raw ``+inf`` rejection.
- Noisy mode takes one fresh observation of the returned design. It supplies both the returned
  objective and the final constraint evidence, so both describe one model response. The check
  also requires each mapped residual within a tolerance. The verdict of the solver covers the
  requirements that only the solver sees: bounds, linear constraints, and integer variables.
  The final verdict therefore combines both checks.

When the evaluation budget denied the initial batch, the solver evaluated no design, so no
observation runs.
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
from designoptpy.core.choices import choice_key, parse_choice
from designoptpy.core.evaluation import (
    ScoreFunction,
    ScoreOptions,
    deficit_to_label_score,
    finite_solver_residuals,
)
from designoptpy.point.adapters import ScipyMinimizeOptions
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.methods.multiobjective import pareto_hypervolume
from designoptpy.point.methods.pareto_search import ParetoSearchOptions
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
    """One uncached mapping call: its design rows and responses.

    Attributes
    ----------
    designs : FloatArray
        Full design rows of the call, with fixed coordinates restored.
    performance : FloatArray
        Performance response columns, one row per design.
    physical_feasibility : FloatArray
        Physical feasibility response columns, one row per design.
    metadata : object | None
        Response metadata of the call, or None.
    """

    designs: FloatArray
    performance: FloatArray
    physical_feasibility: FloatArray
    metadata: object | None = None


@dataclass(frozen=True, slots=True, eq=False)
class MappedOptimizationResult(ImmutableArrayRecord):
    """Result of a mapped scalar workflow: the full design, the solver result, and mapping records.

    Caching and record limits change the retained records, not the model row count.

    Attributes
    ----------
    design : FloatArray
        Full returned design with fixed coordinates restored.
    objective : float
        Reported objective of the returned design. Positive infinity when the model rejected the
        qualifying observation, because the finite placeholder of the solver is not an objective
        value. In noisy mode, the objective of the fresh final observation on the solver's
        objective scale: the scalarization and constraint terms of
        ``optimization.evaluation_options`` applied to the fresh mapped values. Otherwise equal to
        ``optimization.objective_value``. NaN when the evaluation budget denied the initial batch.
    optimization : OptimizationResult
        Solver result of the free-coordinate problem, with the final qualification applied to
        ``feasible``, ``success``, ``status``, and ``message``. A failed qualification reports
        REJECTED_DESIGN, FINAL_FEASIBILITY_FAILED, or FINAL_OBJECTIVE_THRESHOLD_FAILED. A
        non-Bayesian copy reports the qualified objective in ``objective_value``. A Bayesian copy
        reports positive infinity for a rejected design and otherwise keeps the objective of its
        selected observation, because that record identifies the observation by index. After a
        denied initial batch, ``feasible`` stays None.
    evaluations : tuple[ResponseRecord, ...]
        Mapping records kept by ``response_retention``.
    number_of_evaluations : int
        Uncached model rows, including any final observation, independent of retention.
    response_retention : {"none", "metrics", "all"}
        Effective retention policy; "metrics" keeps the first and the latest record.
    responses_truncated : bool
        Whether ``maximum_response_records`` discarded earlier records.
    final_evaluation : ResponseRecord | None
        Mapping record that qualified the returned design: the fresh final observation in noisy
        mode, otherwise the response of the returned design. None after a denied initial batch, and
        None for a deterministic Bayesian result, whose ``selected_observation_index`` identifies
        the observation; ``response_retention="all"`` keeps the record of its batch.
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
    """Result of a mapped Pareto workflow: the full archive designs and per-row qualification.

    The archive is the nondominated set of feasible tradeoffs: no archive design is at least as good
    in every objective and strictly better in one than another archive design. Each row is qualified
    with one model observation of its design.

    Attributes
    ----------
    designs : FloatArray
        Full archive designs with fixed coordinates restored, shape (n_archive, n_variables).
    objectives : FloatArray
        Objective rows aligned with ``designs``, shape (n_archive, n_objectives); from the fresh
        archive observation in noisy mode. A rejected row holds positive infinity in every column.
    rejected : BoolArray
        Shape (n_archive,). True marks an archive design that the model rejected.
    final_feasible : BoolArray
        Shape (n_archive,). True marks a row that passed its final check. In deterministic mode it
        equals ``~rejected``. In noisy mode it also requires mapped inequality residuals and
        absolute equality residuals within ``constraint_tolerance``.
    optimization : MultiobjectiveOptimizationResult
        Pareto-search result of the free-coordinate problem. When a row fails its final check, a
        copy with ``feasible`` and ``success`` False and the status REJECTED_DESIGN (any rejected
        row) or FINAL_FEASIBILITY_FAILED. ``optimization.feasible`` is True only when every row
        passes.
    evaluations : tuple[ResponseRecord, ...]
        Mapping records kept by ``response_retention``.
    final_evaluation : ResponseRecord | None
        Observation of the archive designs for the final check, or None for an empty archive.
    number_of_evaluations : int
        Uncached model rows, including the archive observation.
    response_retention : {"none", "metrics", "all"}
        Effective retention policy; "metrics" keeps the first and the latest record.
    responses_truncated : bool
        Whether ``maximum_response_records`` discarded earlier records.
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
    """Minimize quantities derived from the responses of a bottom-up mapping.

    The solver varies the free coordinates; the mappers turn each response into objective and
    constraint values. The module docstring explains fixed coordinates, model rejection, the
    response cache, and the final qualification of the returned design.

    Parameters
    ----------
    mapping : BottomUpMapping
        Response provider for full design rows. Its ``response`` method returns a result that
        :func:`designoptpy.core.coerce_mapping_result` accepts. An absent response group becomes a
        zero-column matrix.
    initial_design : object
        One initial design, as a vector or a one-row matrix, or an empty start with zero rows (for
        example ``np.empty((0, n_variables))``). Fixed coordinates keep the values of this design.
        Population solvers generate candidates from this design and the bounds. An empty start
        requires bounds of every variable and no fixed variable; the solver then receives a
        ``(0, n_free)`` start, and a solver that needs a start raises an error.
    lower, upper : object
        Bounds of every variable, or of the free variables only in their design order. For
        free-only bounds, the initial design supplies the bounds of the fixed variables.
    objective : Callable[[FloatArray, FloatArray], FloatArray | float]
        Mapper called as ``objective(performance, physical_feasibility)`` with the usable rows. It
        returns objective columns, one row per input row; one column is a scalar objective, and
        several columns are scalarized by the solver. It must accept an empty batch, which learns
        an unknown output width; once the width is known, a batch without usable rows does not call
        the mapper.
    inequality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Optional mapper of inequality residual columns, with the inputs of ``objective``. A value
        ``<= 0`` is satisfied. ``-inf`` marks an inactive inequality, with the row-level provenance
        rule of the module docstring.
    equality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Optional mapper of finite equality residual columns; a zero value is satisfied.
    combined : Callable[[FloatArray, FloatArray], tuple[...]] | None
        Optional mapper that returns ``(inequality, equality)`` in one call per batch, so work
        shared by both groups runs once. Each group follows the rules of its separate mapper and
        keeps its width. None or an empty vector is an absent group. While a width is unknown, a
        batch without usable rows calls the mapper once with zero-row matrices. Cannot be mixed with
        ``inequality`` or ``equality``.
    fixed_variables : object | None
        Boolean mask, one entry per design variable; True holds a coordinate at its initial value.
        None leaves every coordinate free. At least one coordinate must stay free.
    solver : str | SolverFunction
        Scalar solver, with the rules of :func:`~designoptpy.point.solve`; default
        ``"scipy-minimize"``. Use :func:`optimize_quantities_of_interest_pareto` for a Pareto
        front.
    options : SolverOptions | None
        Options of the selected solver, for example ``ScipyMinimizeOptions`` for
        ``"scipy-minimize"``. A custom solver receives the value unchanged. None uses the solver
        defaults.
    response_retention : {"none", "metrics", "all"}, default="metrics"
        Retain no records, the first and the latest record, or every uncached record.
    maximum_response_records : int or None
        Optional positive cap on the retained records in "all" mode; the newest records stay.
    evaluation_budget : EvaluationBudget | None
        Optional cap on the solver callback rows, cache hits included. The final observation of the
        returned design is not a solver callback, so the budget does not limit it.
    noisy_repeat_evaluations : bool, default=False
        True evaluates the mapping again for every solver request and qualifies the returned design
        with one fresh final observation. ``optimization.feasible`` is then True only when the
        final check and the solver verdict both pass, and None when the final check passes but the
        solver gave no verdict. An ``OBJECTIVE_THRESHOLD`` stop is checked again against the final
        objective; a failed check sets ``success`` False and the status
        FINAL_OBJECTIVE_THRESHOLD_FAILED.
    constraint_tolerance : float | None, default=None
        Finite nonnegative allowance of the noisy final check for the mapped inequality residuals
        and the absolute mapped equality residuals. None uses the tolerance of the solver verdict,
        so both checks judge residuals alike: the ``constraint_tolerance`` that the result records
        (a Bayesian override), otherwise the tolerance of the mapped constraint source, 1e-6.
        Deterministic mode does not use it.
    response_cache_size : int, default=1
        Positive number of distinct request matrices whose responses the cache stores; the least
        recently used leaves first. The default 1 reuses only the latest request. A larger cache
        serves a request that repeats an older one. Example: a gradient solver estimates the
        objective gradient and then the constraint Jacobian by finite differences over the same
        probe designs. A size of ``2 * n_free + 1``, for ``n_free`` free coordinates, lets the
        constraint sweep of a central difference reuse the objective sweep. For a deterministic
        mapping, the design, objective, and status stay the same, ``number_of_evaluations`` falls,
        ``evaluations`` holds fewer records, and ``final_evaluation`` can be an earlier record of
        the same design. The cache holds up to this many records in memory.

    Returns
    -------
    MappedOptimizationResult
        Full returned design, reported objective, qualified solver result, retained mapping
        records, and the record that qualified the returned design.

    Raises
    ------
    ValueError
        The inputs are invalid, ``solver`` is ``"pareto-search"``, a mapper returns a value that
        its kind does not allow, ``constraint_tolerance`` is negative or not finite,
        ``response_cache_size`` is not a positive integer, or ``combined`` is mixed with
        ``inequality`` or ``equality`` (checked before any model call).
    TypeError
        ``noisy_repeat_evaluations`` is not a boolean, or ``fixed_variables`` is not a boolean
        mask.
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
    """Approximate the Pareto front of quantities derived from the responses of a bottom-up mapping.

    The function runs ``"pareto-search"`` on the mapped objective columns, which stay separate
    instead of scalarized. Mappers, rejection, the response cache, and retention follow
    :func:`optimize_quantities_of_interest`. After the search, the workflow qualifies each archive
    row:

    1. It observes the archive once. Deterministic mode reuses a stored response of exactly these
       rows; noisy mode observes every archive design again. This costs up to one model row per
       archive design.
    2. It rejects each row with a raw ``+inf`` response: ``rejected`` is True and the objective row
       is positive infinity.
    3. In noisy mode, the returned objective rows come from the fresh observation, and a row fails
       when a mapped inequality residual, or an absolute mapped equality residual, exceeds
       ``constraint_tolerance``.
    4. When any row fails, ``optimization`` gets ``success`` False and a qualification status.
    5. In noisy mode, a search that reached its hypervolume target is checked again with the fresh
       objective rows. A miss sets ``success`` False, the status FINAL_OBJECTIVE_THRESHOLD_FAILED,
       and ``final_hypervolume`` of the fresh rows.

    The rejection inequality normally keeps rejected rows out of the archive already; the check
    verifies the returned rows from model evidence, independently of the solver tolerance.

    Parameters
    ----------
    mapping : BottomUpMapping
        Response provider for full design rows, as for :func:`optimize_quantities_of_interest`.
    initial_design : object
        One initial design, as a vector or a one-row matrix, or an empty start with zero rows. The
        search adds generated members to complete its population. An empty start requires bounds
        of every variable and no fixed variable.
    lower, upper : object
        Bounds, as for :func:`optimize_quantities_of_interest`.
    objective : Callable[[FloatArray, FloatArray], FloatArray]
        Mapper called as ``objective(performance, physical_feasibility)`` with the usable rows. It
        returns one row per input row and at least two objective columns.
    inequality, equality, combined
        Optional constraint mappers, as for :func:`optimize_quantities_of_interest`.
    fixed_variables : object | None
        Boolean mask, as for :func:`optimize_quantities_of_interest`.
    options : ParetoSearchOptions | None
        Pareto-search controls. None uses ``ParetoSearchOptions()``.
    response_retention, maximum_response_records, response_cache_size
        As for :func:`optimize_quantities_of_interest`.
    evaluation_budget : EvaluationBudget | None
        Optional cap on the solver callback rows. The archive observation is not a solver callback.
    noisy_repeat_evaluations : bool, default=False
        True evaluates the mapping again for every solver request and observes every archive design
        again after the search.
    constraint_tolerance : float | None, default=None
        Finite nonnegative allowance of the noisy final check of each archive row. None uses the
        tolerance of the mapped constraint source, 1e-6, which the search verdict also uses.
        Deterministic mode does not use it.

    Returns
    -------
    MappedParetoResult
        Full archive designs, objective rows, per-row rejection and final-check masks, the
        qualified Pareto-search result, retained records, the archive observation, and model rows.

    Raises
    ------
    ValueError
        The inputs are invalid, the objective mapper returns fewer than two columns, a mapper
        returns a value that its kind does not allow, ``constraint_tolerance`` is negative or not
        finite, ``response_cache_size`` is not a positive integer, or ``combined`` is mixed with
        ``inequality`` or ``equality``.
    TypeError
        ``noisy_repeat_evaluations`` is not a boolean, or ``fixed_variables`` is not a boolean
        mask.

    Notes
    -----
    Success of the search does not certify that it found the complete Pareto front.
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
        """Return the mapped objective rows of free design rows; rejected rows hold placeholders."""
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
        response_retention=cache.retention,
        responses_truncated=cache.responses_truncated,
    )


def _mapping_measures(mapping: BottomUpMapping, designs: FloatArray) -> _ResponseParts:
    """Return the performance and physical feasibility measures and the metadata of full designs.

    An absent measure group becomes a matrix with zero columns and one row per design.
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
    """Run the mapped scalar workflow shared by the public entry points.

    The workflow has four steps:

    1. It checks the inputs and builds the free-coordinate problem on one response cache.
    2. It solves the problem with the selected solver.
    3. It finds the observation that qualifies the returned design: a fresh final observation in
       noisy mode, otherwise the selected observation.
    4. It qualifies the solver result with that observation and reports the objective.

    A NaN solver objective means that the budget denied the initial batch. Steps 3 and 4 then
    observe nothing, so no model row is added for a design that the solver never evaluated.

    Parameters
    ----------
    response : Callable[[FloatArray], _ResponseParts]
        Response callback of full design rows: performance values, physical feasibility values,
        and metadata.
    objective_width : int | None
        Known number of objective columns, or None to learn it from the mapper. A known width
        spares the mapper a call for a batch without usable rows.
    physical_feasibility_check : bool
        True also requires every raw physical value of the qualifying observation to be at most
        zero. :func:`optimize_performance_score` sets it.
    omit_constant_rejection : bool
        True lets the workflow give the solver no constraint source when the rejection inequality is
        the only constraint and is constant near the start
        (:func:`_rejection_inequality_is_uninformative`).
    initial_design, lower, upper, objective, inequality, equality, combined, fixed_variables
        As for :func:`optimize_quantities_of_interest`.
    solver, options, response_retention, maximum_response_records, evaluation_budget
        As for :func:`optimize_quantities_of_interest`.
    noisy_repeat_evaluations, constraint_tolerance, response_cache_size
        As for :func:`optimize_quantities_of_interest`.

    Returns
    -------
    MappedOptimizationResult
        Result described by :func:`optimize_quantities_of_interest`.

    Raises
    ------
    ValueError
        The solver returns a Pareto result, or an input is invalid as for
        :func:`optimize_quantities_of_interest`.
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
        """Return the solver objective of free design rows from the cached response."""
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
        response_retention=cache.retention,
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
    """Minimize a weighted performance-deficit score subject to physical feasibility.

    The objective is a score of the performance deficits. The physical feasibility deficits, scaled
    by positive weights, are inequality constraints of the solver. The solver tolerance only guides
    the search: the final check of the selected observation uses the requirement label
    ``deficit <= 0``. A positive raw physical deficit there gives ``feasible`` and ``success`` False
    and the status FINAL_FEASIBILITY_FAILED, whatever the solver reported. A raw ``+inf`` deficit
    gives REJECTED_DESIGN and the score ``+inf``. The module docstring explains the deficits, model
    rejection, and the final qualification.

    Parameters
    ----------
    evaluator : DesignEvaluator
        Provider of performance and physical feasibility deficits, one row per design. Its
        ``evaluate`` method returns a result that :func:`designoptpy.core.coerce_evaluation`
        accepts. A measure result, such as ``MappingResult``, raises ``TypeError``: a measure is a
        raw quantity, and a score of measures would rank designs by the wrong quantity.
    initial_design, lower, upper, fixed_variables
        As for :func:`optimize_quantities_of_interest`.
    performance_weight : array-like
        Positive finite scalar weight, or one weight per performance requirement, of the score.
    physical_feasibility_weight : array-like
        Positive finite scalar weight, or one weight per physical requirement, of the solver
        residuals. Positive weights keep the sign of each deficit.
    score_good, score_bad : callable or str, optional
        Rules of :func:`designoptpy.core.evaluation.deficit_to_label_score` for satisfying and
        violating performance rows: a custom callable or a rule name, ``"geometric-mean"`` or
        ``"worst-case"`` for ``score_good`` and ``"euclidean-norm"`` or ``"worst-case"`` for
        ``score_bad``. The default score is the negative weighted geometric mean of the margins
        for satisfying rows and the weighted Euclidean norm of the violations for violating rows.
    score_good_options, score_bad_options : sequence or mapping, optional
        Arguments of the matching custom callable: a sequence supplies them by position, and a
        dictionary-like mapping by name. A built-in rule takes no options.
    solver : str | SolverFunction
        Scalar solver, with the rules of :func:`~designoptpy.point.solve`; default
        ``"scipy-minimize"``.
    options : SolverOptions | None
        Options of the selected solver; None uses the solver defaults.
    response_retention, maximum_response_records, evaluation_budget
        As for :func:`optimize_quantities_of_interest`.
    noisy_repeat_evaluations : bool, default=False
        As for :func:`optimize_quantities_of_interest`. The final check of the fresh observation
        requires no raw ``+inf`` and every raw physical deficit at most zero.
    response_cache_size : int, default=1
        As for :func:`optimize_quantities_of_interest`. A size of ``2 * n_free + 1`` lets the
        finite-difference sweep of the physical residuals reuse the objective sweep.

    Returns
    -------
    MappedOptimizationResult
        Full returned design, weighted deficit score, qualified solver result, retained evaluator
        records, and the record that qualified the returned design. The score is positive infinity
        when the evaluator rejected the returned design.

    Raises
    ------
    ValueError
        The inputs are invalid, a weight is not positive and finite, or the default score receives
        no performance requirement column.
    TypeError
        The evaluator returns a measure result, ``noisy_repeat_evaluations`` is not a boolean, or
        ``fixed_variables`` is not a boolean mask.

    Notes
    -----
    A solver tolerance ``t`` accepts a weighted residual up to ``t``, that is a raw deficit up to
    ``t / weight``. Such a design violates its requirement label, so the final check reports it as
    infeasible.

    With the default solver, the workflow can give the solver no rejection inequality. The column is
    -1 near an accepted start, so it carries no information there, but ``"scipy-minimize"`` with
    SLSQP or trust-constr estimates a constraint Jacobian by finite differences, and the constant
    column would cost model rows at every iterate. The workflow omits the column when the solver is
    ``"scipy-minimize"`` in any spelling of :func:`~designoptpy.point.solve`, ``options`` is None or
    selects SLSQP or trust-constr, the mode is deterministic, the evaluator has no physical
    requirement, a budget (if any) admits a row, and the one start is accepted and strictly inside
    the free bounds (:func:`_rejection_inequality_is_uninformative`). The check of the
    start reuses its response, so it adds no model row. Without the column, the solver sees a
    rejected row only through the objective placeholder 1 and can follow another path, so counts and
    designs can differ from a run with the column. The final check still reports REJECTED_DESIGN.

    The default score has a kink where an active requirement has zero margin, because the geometric
    mean of the margins falls to zero there. A gradient solver started at such a design can stop at
    once. Start strictly inside or strictly outside the limits.
    """

    def deficits(designs: FloatArray) -> _ResponseParts:
        """Return the performance and physical deficits and the metadata of full designs."""
        evaluation = coerce_evaluation(evaluator.evaluate(designs), designs.shape[0])
        return (
            evaluation.performance_deficit,
            evaluation.physical_feasibility_deficit,
            evaluation.metadata,
        )

    def objective(performance: FloatArray, _physical: FloatArray) -> FloatArray:
        """Return the weighted deficit score of each performance row, shape (n_samples,)."""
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
        """Return the weighted physical residuals of the usable rows; ``-inf`` becomes -1."""
        return finite_solver_residuals(physical, physical_feasibility_weight)

    # The name rule of solve: the choice-name rule of designoptpy.core.choices.
    default_gradient_solver = (
        isinstance(solver, str) and choice_key(solver) == "scipy-minimize"
    ) and (
        options is None
        or (
            isinstance(options, ScipyMinimizeOptions)
            and options.method in ("SLSQP", "trust-constr")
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
    """Response cache with exact-request reuse, shared by the mapped objective and constraints.

    The module docstring explains the reuse rule. When the cache is full, a new request evicts the
    least recently used request (LRU eviction). The cache also keeps the retained records and the
    count of uncached model rows.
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
        """Check the retention policy and the cache size, and start with an empty cache.

        An empty start (zero initial rows) has no fixed coordinate, so its reference row is a
        placeholder that :meth:`expand` always overwrites.

        Parameters
        ----------
        response : Callable[[FloatArray], _ResponseParts]
            Response callback of full design rows.
        initial : FloatArray
            Initial designs, shape (n_starts, n_variables). The first row supplies the fixed values.
        fixed : np.ndarray
            Boolean fixed-coordinate mask, shape (n_variables,).
        retention : {"none", "metrics", "all"}
            Record retention policy.
        maximum_records : int | None
            Positive cap on the retained records in "all" mode, or None for no cap.
        objective_width : int | None
            Known number of objective columns, or None to learn it from a response.
        noisy : bool
            True disables reuse, because repeated observations can differ.
        cache_size : int, default=1
            Positive number of distinct request matrices whose responses the cache stores.

        Raises
        ------
        ValueError
            ``retention`` is not a known policy, or ``maximum_records`` or ``cache_size`` is not a
            positive integer.
        """
        retention = parse_choice(retention, ("none", "metrics", "all"), name="response_retention")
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
        """Return full designs, shape (n_samples, n_variables), with fixed coordinates restored."""
        free = as_points(free_points, dimension=int(np.count_nonzero(~self.fixed)))
        full = np.repeat(self.initial.reshape(1, -1), free.shape[0], axis=0)
        full[:, ~self.fixed] = free
        return full

    def evaluate(self, free_points: object, *, fresh: bool = False) -> ResponseRecord:
        """Return the response of free design rows, from the cache for an identical request.

        Outside noisy mode, a new response is stored. Each new response counts in
        ``number_of_evaluations``. "metrics" retention
        keeps the first and the latest record; a finite "all" cap discards the oldest records.

        Parameters
        ----------
        free_points : object
            Free design coordinates, one sample per row.
        fresh : bool, default=False
            True requests a new observation also for an identical request. Outside noisy mode, the
            new response replaces the stored response of that request.

        Returns
        -------
        ResponseRecord
            Full designs, performance and physical feasibility arrays, and metadata. A reused
            request returns the stored record itself.

        Notes
        -----
        The key of a request is its shape and the bytes of its values. ``as_points`` admits only
        finite float64 values. Two finite floats are equal exactly when their bits are equal, except
        for the two signed zeros, and adding 0.0 turns -0.0 into +0.0. Two requests therefore have
        the same key exactly when ``np.array_equal`` holds for them.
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
    """Decide whether the rejection inequality is the only solver constraint and is constant.

    The function returns True when all of these conditions hold:

    1. The mode is deterministic, so the start response can be reused.
    2. The run has one start, strictly inside the bounds of every free coordinate. A projected or
       bound-aware probe from a start on a bound can leave the start.
    3. An evaluation budget, if any, admits at least one row, so the solver evaluates the start.
    4. The start response is not rejected.
    5. The mapped residuals of the start have no column, so the rejection column is the only
       constraint.

    For conditions 4 and 5, the function observes the start once through the response cache. The
    first solver request is the same design and reuses that response, so the check adds no model
    row.

    Parameters
    ----------
    cache : _ResponseCache
        Response cache of the workflow.
    initial : FloatArray
        Full start designs, shape (n_starts, n_variables).
    bounds : Bounds
        Full design bounds.
    fixed : np.ndarray
        Fixed-coordinate mask, shape (n_variables,).
    inequality, equality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Separate residual mappers of the workflow.
    combined : _CombinedMapper | None
        Combined residual mapper of the workflow.
    noisy : bool
        True when every request needs a fresh observation.
    evaluation_budget : EvaluationBudget | None
        Optional row cap of the solver callbacks.

    Returns
    -------
    bool
        True when the workflow can give the solver no constraint source.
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
    """Reject a combined constraint mapper together with a separate one, before any model work.

    A separate mapper next to a combined one would be unused or a second source of the same group.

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
    """Return the solver constraint source of the mappers, with one combined callback.

    The callback evaluates the shared cached response and returns :func:`_constraint_values`, so the
    rejection inequality is always the last inequality column, even without a mapper.
    """

    def combined_constraints(points: FloatArray) -> tuple[FloatArray | float, FloatArray | float]:
        """Return the mapped inequality and equality residuals of design rows."""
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

    Each mapper receives the usable rows. A combined mapper runs once for both groups
    (:func:`_combined_values`). An absent group is a zero-column matrix.

    Parameters
    ----------
    cache : _ResponseCache
        Response cache; it records the output width of each mapper.
    response : ResponseRecord
        Mapping response whose rows the residuals describe.
    inequality, equality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Separate residual mappers, or None.
    combined : _CombinedMapper | None
        Combined residual mapper, or None; it excludes the separate mappers.

    Returns
    -------
    inequality, equality : numpy.ndarray
        Finite residual matrices, one row per response row. The last inequality column is the
        rejection inequality.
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

    When no row is usable and both widths are known, the mapper is not called. While a width is
    unknown, the mapper receives zero-row matrices, so one call learns both widths. None or an empty
    vector is an absent group. Each group then passes the checks of :func:`_solver_values`.

    Parameters
    ----------
    cache : _ResponseCache
        Response cache; it records the inequality and equality widths.
    response : ResponseRecord
        Mapping response whose rows the residuals describe.
    combined : _CombinedMapper
        Mapper ``(performance, physical_feasibility) -> (inequality, equality)``.

    Returns
    -------
    inequality, equality : numpy.ndarray
        Finite residual matrices, one row per response row, without the rejection column.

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
    """Return whether one group of a combined mapper output is absent: None or an empty vector."""
    if output is None:
        return True
    values = as_float_array(output, name=f"mapped {callback_kind}")
    return bool(values.ndim == 1 and values.size == 0)


def _rejected_rows(response: ResponseRecord) -> np.ndarray:
    """Return a mask, one entry per response row, of the rows with a raw ``+inf`` response."""
    return np.any(np.isposinf(response.performance), axis=1) | np.any(
        np.isposinf(response.physical_feasibility), axis=1
    )


def _mapped_values(
    cache: _ResponseCache,
    response: ResponseRecord,
    mapper: Callable[[FloatArray, FloatArray], FloatArray | float],
    callback_kind: Literal["objective", "inequality", "equality"],
) -> FloatArray:
    """Apply a mapper to the usable rows of a response and return finite solver values.

    A known width with no usable row needs no mapper call. :func:`_solver_values` checks the output
    and adds the placeholders of the rejected rows.

    Parameters
    ----------
    cache : _ResponseCache
        Response cache; it records the output width of each mapper.
    response : ResponseRecord
        Mapping response of the requested design rows.
    mapper : Callable[[FloatArray, FloatArray], FloatArray | float]
        Mapper ``(performance, physical_feasibility) -> values``.
    callback_kind : {"objective", "inequality", "equality"}
        Solver callback kind of the values.

    Returns
    -------
    FloatArray
        Finite values, shape (n_rows, n_columns). Objective values have at least one column.

    Raises
    ------
    ValueError
        As for :func:`_solver_values`.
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

    This is the one rule set of the mapped values, for separate mappers and for each group of a
    combined mapper. A first output records the width of its kind in the cache. Inequality ``-inf``
    values that pass the row-level provenance rule become -1 (``finite_solver_residuals``). Rejected
    rows get the objective placeholder 1 or the residual placeholder 0.

    Parameters
    ----------
    cache : _ResponseCache
        Response cache; it records the output width of each mapper.
    response : ResponseRecord
        Mapping response of the requested design rows.
    output : object
        Mapper output for the usable rows: a scalar, a vector, or a matrix.
    callback_kind : {"objective", "inequality", "equality"}
        Solver callback kind of the values.

    Returns
    -------
    FloatArray
        Finite values, shape (n_rows, n_columns). Objective values have at least one column.

    Raises
    ------
    ValueError
        The output does not have one row per usable design, changes its width, has no objective
        column, or holds a value that its kind does not allow: NaN, ``+inf``, ``-inf`` outside an
        inequality, or an inequality ``-inf`` without a raw ``-inf`` in the same row.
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
    """Qualify a solver result with the selected observation of its design, in deterministic mode.

    The accounting boundary already checked the mapped constraints, but with the solver tolerance.
    This function checks the raw evidence of the selected observation:

    - A Bayesian result identifies its selected observation by index. The function reads its
      residuals in ``selected_constraints`` and evaluates no model.
    - Another result uses the response of the returned design: a stored response of exactly that
      design, or one more observation.

    The rejection column is unweighted, so a Bayesian tolerance override does not affect it. The
    stored Bayesian residuals of the physical requirements are weighted, but positive weights keep
    the sign of each raw deficit, and ``-inf`` maps to -1. A rejected Bayesian row holds the
    residual placeholder 0, so only its rejection column is positive.

    Parameters
    ----------
    cache : _ResponseCache
        Response cache of the workflow.
    result : OptimizationResult
        Solver result after the final check of the accounting boundary.
    physical_feasibility_check : bool, default=False
        True requires every raw physical value of the selected observation to be at most zero.

    Returns
    -------
    result : OptimizationResult
        ``result`` unchanged, or a copy from :func:`_withdraw_success`: REJECTED_DESIGN with the
        objective positive infinity, also for a Bayesian copy, or FINAL_FEASIBILITY_FAILED with the
        objective kept.
    record : ResponseRecord | None
        Mapping record that qualified the returned design; None for a Bayesian result.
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
    """Return a caller tolerance as a finite nonnegative float, or None when the caller gave None.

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
    """Return the residual tolerance of the noisy final check.

    Parameters
    ----------
    explicit_tolerance : float | None
        Checked caller tolerance, or None.
    result : OptimizationResult | MultiobjectiveOptimizationResult
        Solver result. A result that records ``constraint_tolerance``, such as a Bayesian result
        with an override, states the tolerance of its verdict.
    problem : OptimizationProblem
        Free-coordinate problem that the solver received.

    Returns
    -------
    float
        The explicit tolerance; else the tolerance that the result records; else
        ``problem.constraint_tolerance``, which the other solver verdicts use.

    Notes
    -----
    The solver verdict and the final check then judge residuals alike, so a stricter default cannot
    reject a residual that the solver accepted.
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

    The first failed check sets the status:

    - a raw ``+inf`` rejection: REJECTED_DESIGN;
    - with ``physical_feasibility_check``, a positive raw physical value: FINAL_FEASIBILITY_FAILED;
    - a mapped inequality residual or absolute equality residual above ``constraint_tolerance``:
      FINAL_FEASIBILITY_FAILED;
    - an ``OBJECTIVE_THRESHOLD`` stop whose final objective exceeds ``objective_threshold``:
      FINAL_OBJECTIVE_THRESHOLD_FAILED.

    A passing check keeps the verdict of the solver, which also describes the solver's own noisy
    observation; the module docstring explains why.

    Parameters
    ----------
    result : OptimizationResult
        Solver result after the final check of the accounting boundary.
    final_evaluation : ResponseRecord
        Fresh one-row observation of the returned design.
    final_objective : float
        Solver-scale objective of that observation; positive infinity when it is rejected.
    final_constraints : tuple[FloatArray, FloatArray]
        Mapped inequality residuals with the rejection column last, and mapped equality residuals,
        of that observation.
    constraint_tolerance : float
        Finite nonnegative residual allowance.
    physical_feasibility_check : bool
        True requires every raw physical value to be at most zero.
    objective_threshold : float | None
        Objective target of an ``OBJECTIVE_THRESHOLD`` stop, or None when unknown.

    Returns
    -------
    OptimizationResult
        Qualified copy. A non-Bayesian copy reports ``final_objective`` in ``objective_value``. A
        Bayesian copy keeps the objective of its selected observation, except that a rejected design
        reports positive infinity.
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

    The copy has ``success`` False, the given status, message, and objective. REJECTED_DESIGN and
    FINAL_FEASIBILITY_FAILED also set ``feasible`` False; FINAL_OBJECTIVE_THRESHOLD_FAILED keeps the
    verdict. A Bayesian copy also sets ``useful_completion`` False. All fields change in one
    construction, because a Bayesian record accepts the objective positive infinity only together
    with the status REJECTED_DESIGN.

    Parameters
    ----------
    result : OptimizationResult
        Solver result after the final check of the accounting boundary.
    message : str
        Explanation of the failed check.
    status : OptimizationStatus
        REJECTED_DESIGN, FINAL_FEASIBILITY_FAILED, or FINAL_OBJECTIVE_THRESHOLD_FAILED.
    objective_value : float
        Reported objective of the copy: positive infinity for a rejected design.

    Returns
    -------
    OptimizationResult
        Qualified copy; ``solver_status`` keeps the termination of the solver run.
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

    The function applies the merit policy that the result records (``result.evaluation_options``) to
    the mapped values of the observation. The value then has the meaning of
    ``result.objective_value``: the same scalarization of several objective columns and the same
    constraint terms. The evaluated problem returns the stored values, so this adds no model work.

    Parameters
    ----------
    problem : OptimizationProblem
        Free-coordinate problem of the workflow.
    result : OptimizationResult
        Solver result whose returned design was observed.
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
    """Return the objective target of an objective-threshold stop, or None when none is known.

    A Bayesian result stores its effective ``objective_threshold``. The options of sampling,
    differential evolution, particle swarm, and the genetic algorithm store one too.
    """
    threshold = getattr(result, "objective_threshold", None)
    if threshold is None:
        threshold = getattr(options, "objective_threshold", None)
    return None if threshold is None else float(threshold)


def _solver_objective(values: FloatArray) -> FloatArray:
    """Return one objective column as shape (n_samples,), and several columns unchanged."""
    return values[:, 0] if values.shape[1] == 1 else values


def _workflow_inputs(
    initial_design: object,
    lower: object,
    upper: object,
    fixed_variables: object | None,
) -> tuple[FloatArray, Bounds, np.ndarray]:
    """Check the start, the bounds, and the fixed-coordinate mask, and return them in full form.

    Free-only bounds take the initial values as the bounds of the fixed coordinates. An empty start
    has no rows: population, sampling, and Bayesian solvers generate their own starts, so a supplied
    design would only add an arbitrary member. The design width then comes from the bounds.

    Parameters
    ----------
    initial_design : object
        One full design, shape (n_variables,) or (1, n_variables), or an empty start, for example
        ``np.empty((0, n_variables))`` or ``[]``.
    lower, upper : object
        Bounds of every variable or of the free variables only. An empty start requires bounds of
        every variable.
    fixed_variables : object | None
        Boolean mask, shape (n_variables,), or None for no fixed variable.

    Returns
    -------
    initial : FloatArray
        Initial design, shape (1, n_variables), or (0, n_variables) for an empty start.
    bounds : Bounds
        Full bounds that contain ``initial``.
    fixed : np.ndarray
        Boolean fixed-coordinate mask, shape (n_variables,).

    Raises
    ------
    TypeError
        The mask is not one boolean per variable.
    ValueError
        There is more than one initial design, or every variable is fixed. An empty start has fixed
        variables or bounds that do not cover every variable. The bounds have another length, or
        the initial design lies outside the bounds.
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
    """Return the default deficit score of each row, shape (n_samples,).

    Parameters
    ----------
    deficits : FloatArray
        Signed requirement deficits, shape (n_samples, n_requirements), ``n_requirements >= 1``.
    weight : object
        Positive finite scalar weight, or one weight per requirement.

    Returns
    -------
    FloatArray
        Score of :func:`designoptpy.core.evaluation.deficit_to_label_score` with its default rules:
        nonpositive when every requirement holds, positive for a violation, and positive infinity
        for an explicit rejection.

    Raises
    ------
    ValueError
        A weight is invalid, or there is no requirement column.
    """
    weights = _weights(weight, deficits.shape[1])
    if deficits.shape[1] == 0:
        raise ValueError("performance deficits must contain at least one requirement")
    _, scores = deficit_to_label_score(deficits, weights)
    return scores


def _weights(value: object, size: int) -> FloatArray:
    """Return positive finite weights, shape (size,), from a scalar or one weight per column.

    Positive weights keep the sign of each residual, so they keep the feasibility convention.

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
