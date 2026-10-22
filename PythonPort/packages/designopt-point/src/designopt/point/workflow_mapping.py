"""Optimize measures and scores derived from bottom-up mapping responses.

Return a MappedOptimizationResult: the reconstructed full design, the free-coordinate solver result,
and the retained ResponseRecord evidence of the mapping calls. Response output groups separate
performance from physical-feasibility values. The mapping and evaluator interfaces are the core
protocols ``designopt.core.BottomUpMapping`` and ``designopt.core.DesignEvaluator``. Restore fixed
design coordinates before calling the mapping and reuse its latest response. The shared response
cache avoids duplicate model work across objective and constraint requests. An identical request or
a uniquely matched row subset reuses that response. Repeated coordinates with distinct observations
do not permit ambiguous subset reuse.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from designopt.core import (
    BottomUpMapping,
    DesignEvaluator,
    coerce_evaluation,
    coerce_mapping_result,
)
from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designopt.core.evaluation import (
    ScoreFunction,
    ScoreOptions,
    deficit_to_label_score,
    finite_solver_residuals,
)
from designopt.point.problem import (
    Bounds,
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
    as_points,
)
from designopt.point.results import (
    BayesianOptimizationResult,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
)
from designopt.point.workflow_dispatch import SolverFunction, SolverOptions, solve

# Performance matrix, physical-feasibility matrix, and metadata of one model batch.
type _ResponseParts = tuple[FloatArray, FloatArray, object | None]


@dataclass(frozen=True, slots=True, eq=False)
class ResponseRecord(ImmutableArrayRecord):
    """One mapped design evaluation retained by a high-level workflow.

    Retain full design rows, response output groups, and auxiliary metadata from one uncached
    mapping call. Pairing inputs and outputs preserves the explanation for a derived objective or
    residual.

    Attributes
    ----------
    designs : FloatArray
        Full design rows evaluated by the response mapping.
    performance : FloatArray
        Performance response columns aligned with the design rows.
    physical_feasibility : FloatArray
        Physical feasibility response columns aligned with the design rows.
    metadata : object | None
        Optional auxiliary mapping output retained with the response.
    """

    designs: FloatArray
    performance: FloatArray
    physical_feasibility: FloatArray
    metadata: object | None = None


@dataclass(frozen=True, slots=True, eq=False)
class MappedOptimizationResult(ImmutableArrayRecord):
    """Optimization result plus reconstructed design and mapping history.

    Return the reconstructed full candidate and underlying free-coordinate solver result. Retain
    mapping records according to response_retention and report actual uncached model rows
    separately. Caching and record limits affect retained evidence, not the full model work count.

    Attributes
    ----------
    design : FloatArray
        Full reconstructed selected design with fixed coordinates restored.
    objective : float
        Selected scalar value copied from optimization.objective_value.
        The solver scalarization and constraint terms determine its meaning.
    optimization : OptimizationResult
        Original solver result for the free coordinate problem.
    evaluations : tuple[ResponseRecord, ...]
        Mapping response records selected by the configured retention policy.
    number_of_evaluations : int
        Actual uncached model rows, independent of response retention.
    response_retention : {"none", "metrics", "all"}
        Effective retained-response policy; metrics keeps first and final records.
    responses_truncated : bool
        Whether an explicit response-record cap discarded earlier records.
    """

    design: FloatArray
    objective: float
    optimization: OptimizationResult
    evaluations: tuple[ResponseRecord, ...]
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
    fixed_variables: object | None = None,
    solver: str | SolverFunction = "scipy-minimize",
    options: SolverOptions | None = None,
    response_retention: Literal["none", "metrics", "all"] = "metrics",
    maximum_response_records: int | None = None,
    evaluation_budget: EvaluationBudget | None = None,
) -> MappedOptimizationResult:
    """Optimize arbitrary quantities derived from one cached bottom-up response.

    Return a full reconstructed candidate from a solver that varies only free design coordinates.
    Map objective and constraint values from performance and physical response arrays.
    Reuse an identical last response or its uniquely matched rows across callback output groups.
    Retain records independently of that cache.
    Retain raw infinite requirement signals. A positive-infinity response rejects its row.
    Mappers receive only nonrejected rows. Multiple objective columns retain solver scalarization.
    Supplied mappers must handle an empty batch to establish unknown output widths.
    Once a width is known, an all-rejected batch does not call that mapper.
    Rejected rows use finite objective placeholders and a permanent rejection inequality.
    Inactive negative-infinity inequalities become finite satisfied solver residuals.
    Ordinary mapper outputs remain finite; NaN always raises an error.

    Bottom-up mapping calculates model responses from design coordinates.
    The cache stores the last input and response so identical requests can reuse model work.
    A unique row match lets final qualification reuse the selected batch observation.
    Duplicate coordinates prevent row-subset reuse because their observations can differ.

    Parameters
    ----------
    mapping : BottomUpMapping
        Bottom-up response provider for full design rows. Its ``response`` method returns a
        result that :func:`designopt.core.coerce_mapping_result` accepts. An absent output
        group becomes a zero-column matrix with one row per design.
    initial_design : object
        Exactly one initial design, as a vector or a one-row sample-major matrix.
        Population solvers generate candidates from this design and the bounds.
        Fixed coordinates retain this design's values for every candidate.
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
        Return objective columns with one row per input row; one column defines a scalar objective.
        Rejected rows are omitted. An empty batch can establish an unknown output width.
    inequality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Optional mapper called with the same two response matrices as objective.
        Return inequality residual columns; values <= 0 are feasible.
    equality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Optional mapper called with the same two response matrices as objective.
        Return equality residual columns; zero values are feasible.
    fixed_variables : object | None
        Boolean mask with one entry per design variable; true entries stay at their initial values.
        None leaves every coordinate free. At least one coordinate must remain free.
    solver : str | SolverFunction
        Optimization solver invoked by the workflow.
    options : SolverOptions | None
        Options record of the selected solver, for example ``ScipyMinimizeOptions`` for the
        default ``"scipy-minimize"``. A custom solver receives the value unchanged. Solver
        defaults are used when omitted.
    response_retention : {"none", "metrics", "all"}, default="metrics"
        Retain no responses, first/final responses, or every uncached response.
        This control is independent of solver history and latest-response caching.
    maximum_response_records : int or None
        Optional hard cap on retained records in ``all`` mode; keep the newest
        records when full. Actual evaluated rows are always counted.
    evaluation_budget : EvaluationBudget | None
        Optional solver callback row caps, including cache hits. Uncached model
        rows are reported separately in ``number_of_evaluations``.

    Returns
    -------
    MappedOptimizationResult
        Reconstructed full candidate, scalar objective, free-coordinate solver result, and
        retained mapping response records.

    Notes
    -----
    For initial_design=[2, 5, 7] and fixed_variables=[False, True, False],
    lower=[0, 3] and upper=[4, 9] bound coordinates 0 and 2.
    Coordinate 1 stays at 5; both reconstructed bounds for that coordinate equal 5.
    The solver varies only the free coordinates.
    The mapping receives reconstructed full designs.
    """

    def measures(designs: FloatArray) -> _ResponseParts:
        """Return the mapping measures of full designs with absent groups as empty matrices.

        Parameters
        ----------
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

    return _optimize_mapped_quantities(
        measures,
        initial_design,
        lower,
        upper,
        objective,
        inequality=inequality,
        equality=equality,
        fixed_variables=fixed_variables,
        solver=solver,
        options=options,
        response_retention=response_retention,
        maximum_response_records=maximum_response_records,
        evaluation_budget=evaluation_budget,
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
    fixed_variables: object | None = None,
    solver: str | SolverFunction = "scipy-minimize",
    options: SolverOptions | None = None,
    response_retention: Literal["none", "metrics", "all"] = "metrics",
    maximum_response_records: int | None = None,
    evaluation_budget: EvaluationBudget | None = None,
    objective_width: int | None = None,
) -> MappedOptimizationResult:
    """Run the shared mapped workflow with an optionally known objective width.

    Retain quantity mapper columns for solver scalarization. The performance-score entry point
    supplies width one, so entirely rejected rows never require its score callback.
    An unknown mapper width requires one empty usable batch to establish its output shape.
    Keep raw response evidence independent of the finite values supplied to solvers.

    Parameters
    ----------
    response, initial_design, lower, upper, objective
        Function returning the response parts of full designs, the full initial design, bounds,
        and the response-to-objective mapper.
    inequality, equality
        Optional response-to-constraint mappers using one usable sample per row.
    fixed_variables
        Boolean mask selecting coordinates held at their initial values.
    solver, options
        Selected optimizer and its native typed controls.
    response_retention, maximum_response_records
        Raw response retention policy and optional retained-record limit.
    evaluation_budget
        Optional objective and constraint callback row limits.
    objective_width
        Known output columns or None when the quantity mapper must declare its width.

    Returns
    -------
    MappedOptimizationResult
        Full candidate, solver result, raw response evidence, and actual model row count.
    """
    initial, bounds, fixed = _workflow_inputs(initial_design, lower, upper, fixed_variables)
    cache = _ResponseCache(
        response,
        initial,
        fixed,
        response_retention,
        maximum_response_records,
        objective_width=objective_width,
    )

    def mapped_objective(free_points: FloatArray) -> FloatArray | float:
        """Evaluate the objective through the configured mapping.

        Restore fixed coordinates through the response cache and pass both measure channels to
        objective. The shared cache avoids reevaluating the mapping for repeated identical
        free-coordinate matrices.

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
        values = _mapped_values(cache, response, objective, "objective")
        return values[:, 0] if values.shape[1] == 1 else values

    constraints = _mapped_constraints(cache, inequality, equality)
    free_problem = OptimizationProblem(
        objective=mapped_objective,
        initial_design=initial[:, ~fixed],
        bounds=Bounds(bounds.lower[~fixed], bounds.upper[~fixed]),
        constraints=constraints,
        evaluation_budget=evaluation_budget,
    )
    optimization = solve(free_problem, solver, options=options)
    if isinstance(optimization, MultiobjectiveOptimizationResult):
        raise ValueError("mapped scalar optimization cannot use pareto-search.")
    optimization = _qualify_rejection_evidence(cache, optimization)
    design = cache.expand(optimization.point.reshape(1, -1))[0]
    return MappedOptimizationResult(
        design=design,
        objective=optimization.objective_value,
        optimization=optimization,
        evaluations=tuple(cache.history),
        number_of_evaluations=cache.number_of_evaluations,
        response_retention=response_retention,
        responses_truncated=cache.responses_truncated,
    )


def optimize_performance_score(
    evaluator: DesignEvaluator,
    initial_design: object,
    lower: object,
    upper: object,
    *,
    performance_weight: object = 1.0,
    physical_feasibility_weight: object = 1.0,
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
) -> MappedOptimizationResult:
    """Minimize performance-deficit score subject to physical feasibility.

    Return a selected full design and its weighted performance deficit score under physical
    feasibility constraints. Use the default deficit scoring rules or supplied good and bad scoring
    callbacks. The score ranks performance while separate weighted physical residuals enforce
    feasibility.

    A deficit is a signed requirement residual: positive values violate a requirement, while
    negative values give satisfaction margins.
    A sequence supplies arguments by order; a dictionary-like mapping supplies arguments by name.

    Parameters
    ----------
    evaluator : DesignEvaluator
        Provider of performance and physical-feasibility deficits with one sample per row.
        Its ``evaluate`` method returns a result that :func:`designopt.core.coerce_evaluation`
        accepts. A measure result, such as ``MappingResult``, raises TypeError.
    initial_design : object
        Exactly one initial design, as a vector or a one-row sample-major matrix.
        Population solvers generate candidates from this design and the bounds.
        Fixed coordinates retain this design's values for every candidate.
    lower : object
        Lower bounds for every design coordinate or only the nonfixed coordinates.
        For nonfixed-only bounds, use their original design coordinate order.
        For nonfixed-only input, the initial design supplies fixed-coordinate lower bounds.
    upper : object
        Upper bounds with the same width and coordinate order as lower.
        The initial design supplies the fixed-coordinate upper bounds for nonfixed-only input.
    performance_weight : object
        Strictly positive scalar or per-performance weight used in the deficit score.
    physical_feasibility_weight : object
        Strictly positive scalar or per-constraint multiplier for feasibility residuals.
    fixed_variables : object | None
        Boolean mask with one entry per design variable; true entries stay at their initial values.
        None leaves every coordinate free. At least one coordinate must remain free.
    score_good, score_bad : callable or {"worst-case", "max"}, optional
        Custom scoring rule forwarded to :func:`designopt.core.evaluation.deficit_to_label_score`
        for satisfying and violating performance rows. The default score is the
        built-in
        score (weighted Euclidean norm of violations, negative weighted geometric mean of margins).
    score_good_options, score_bad_options : sequence or mapping, optional
        Positional or keyword arguments forwarded to the matching callback.
    solver : str | SolverFunction
        Optimization solver invoked by the workflow.
    options : SolverOptions | None
        Options record of the selected solver, for example ``ScipyMinimizeOptions`` for the
        default ``"scipy-minimize"``. A custom solver receives the value unchanged. Solver
        defaults are used when omitted.
    response_retention : {"none", "metrics", "all"}, default="metrics"
        Response retention, independent of solver history and evaluation counts.
    maximum_response_records : int or None
        Optional bound on retained records in ``all`` mode.
    evaluation_budget : EvaluationBudget | None
        Optional complete solver callback row caps, including cached requests.

    Returns
    -------
    MappedOptimizationResult
        Full selected candidate, weighted deficit score, original solver result, and retained
        evaluator response records.

    Notes
    -----
    For initial_design=[2, 5, 7] and fixed_variables=[False, True, False],
    lower=[0, 3] and upper=[4, 9] bound coordinates 0 and 2.
    Coordinate 1 stays at 5; both reconstructed bounds for that coordinate equal 5.
    The solver varies only the free coordinates.
    The evaluator receives reconstructed full designs.
    """

    def deficits(designs: FloatArray) -> _ResponseParts:
        """Return the evaluator deficits of full designs.

        :func:`designopt.core.coerce_evaluation` rejects a measure result. A measure is a raw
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

        Return the configured weighted deficit score for each performance row.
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

        Multiply physical residual columns by positive weights and replace inactive -infinity values
        with -1. A finite negative residual marks a satisfied inactive solver constraint while
        retained response evidence keeps its original output value.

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
    )


class _ResponseCache:
    """Latest-response cache shared by mapped objectives and constraints.

    Retain the latest exact free-coordinate matrix and its reconstructed mapping response.
    Identical requests or unique row subsets reuse the cached response.
    Ambiguous duplicate-row requests evaluate the mapping and increase model row counts.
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
    ) -> None:
        """Validate response retention and initialize the latest-response and row-index state.

        Copy the fixed-coordinate reference design and store an optional known objective width.
        Retained records and callback row totals remain separate from the reusable latest response.
        """
        if retention not in ("none", "metrics", "all"):
            raise ValueError("response_retention must be none, metrics, or all")
        if maximum_records is not None and (
            isinstance(maximum_records, bool)
            or not isinstance(maximum_records, int)
            or maximum_records < 1
        ):
            raise ValueError("maximum_response_records must be a positive integer or None")
        self.response = response
        self.initial = initial[0].copy()
        self.fixed = fixed
        self.last_free: FloatArray | None = None
        self.last_record: ResponseRecord | None = None
        self.last_rows: dict[tuple[float, ...], int | None] = {}
        self.history: list[ResponseRecord] = []
        self.retention = retention
        self.maximum_records = maximum_records
        self.number_of_evaluations = 0
        self.responses_truncated = False
        self.mapper_widths: dict[str, int] = (
            {} if objective_width is None else {"objective": objective_width}
        )
        self.last_served_record: ResponseRecord | None = None
        self.last_served_free: FloatArray | None = None

    def expand(self, free_points: object) -> FloatArray:
        """Restore fixed coordinates for each free design row.

        Copy the initial full design for each requested sample and replace its free coordinates.
        This reconstruction keeps each fixed coordinate at the initial value.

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

    def evaluate(self, free_points: object) -> ResponseRecord:
        """Evaluate a full mapped response, reusing the latest unambiguous evidence.

        Return the cached response for an identical free-coordinate matrix or uniquely matched rows.
        Otherwise evaluate and normalize a new full response.
        Duplicate coordinates in the cached batch prevent ambiguous row-subset reuse.
        Index exact coordinate tuples once per new batch, then look up requested rows.
        Equal numeric tuples share a key, including positive and negative zero.
        This hash-table lookup avoids comparing every requested row with every cached row.
        Keep optional opaque metadata unchanged when selecting rows.
        Count only uncached model rows and retain records under none, metrics, or all policy.
        Metrics keeps the first and most recent records; a finite all-mode cap discards older
        records.

        Parameters
        ----------
        free_points : object
            Free design coordinates, with samples in rows and coordinates in columns.

        Returns
        -------
        ResponseRecord
            Expanded full designs, normalized performance and physical arrays,
            and optional metadata; repeated identical points return the cached record.
        """
        free = as_points(free_points, dimension=int(np.count_nonzero(~self.fixed)))
        if self.last_free is not None and np.array_equal(free, self.last_free):
            assert self.last_record is not None
            self.last_served_record = self.last_record
            self.last_served_free = free.copy()
            return self.last_record
        if self.last_free is not None and free.shape[0] > 0:
            indices = [self.last_rows.get(tuple(row)) for row in free]
            if all(index is not None for index in indices):
                assert self.last_record is not None
                selected = np.asarray(indices, dtype=np.intp)
                record = ResponseRecord(
                    self.last_record.designs[selected],
                    self.last_record.performance[selected],
                    self.last_record.physical_feasibility[selected],
                    self.last_record.metadata,
                )
                self.last_served_record = record
                self.last_served_free = free.copy()
                return record
        designs = self.expand(free)
        performance, physical, metadata = self.response(designs)
        record = ResponseRecord(designs, performance, physical, metadata)
        self.last_free = free.copy()
        self.last_record = record
        self.last_rows = {}
        for index, row in enumerate(free):
            key = tuple(row)
            self.last_rows[key] = None if key in self.last_rows else index
        self.last_served_record = record
        self.last_served_free = free.copy()
        self.number_of_evaluations += designs.shape[0]
        if self.retention == "all":
            self.history.append(record)
            if self.maximum_records is not None and len(self.history) > self.maximum_records:
                del self.history[0]
                self.responses_truncated = True
        elif self.retention == "metrics":
            if len(self.history) < 2:
                self.history.append(record)
            else:
                self.history[-1] = record
        return record


def _mapped_constraints(
    cache: _ResponseCache,
    inequality: Callable[[FloatArray, FloatArray], FloatArray | float] | None,
    equality: Callable[[FloatArray, FloatArray], FloatArray | float] | None,
) -> NonlinearConstraints:
    """Map raw responses to inequality and equality constraint arrays.

    Always append a row-wide rejection inequality, even when no mapper applies.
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

    Returns
    -------
    NonlinearConstraints
        Constraint source with one combined callback.
    """

    def combined(points: FloatArray) -> tuple[FloatArray | float, FloatArray | float]:
        """Evaluate and concatenate the configured constraint groups.

        Evaluate the shared response and apply each supplied residual mapper.
        For an absent group, return a zero-column matrix with the requested sample count.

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
        response = cache.evaluate(points)
        inequality_values: FloatArray | float = (
            np.empty((points.shape[0], 0))
            if inequality is None
            else _mapped_values(cache, response, inequality, "inequality")
        )
        equality_values: FloatArray | float = (
            np.empty((points.shape[0], 0))
            if equality is None
            else _mapped_values(cache, response, equality, "equality")
        )
        rejection = np.where(_rejected_rows(response), 1.0, -1.0).reshape(-1, 1)
        return np.hstack((inequality_values, rejection)), equality_values

    return NonlinearConstraints(combined=combined)


def _rejected_rows(response: ResponseRecord) -> np.ndarray:
    """Identify explicit model rejection independently of derived mapper values.

    Positive infinity in either raw channel rejects the design. Negative infinity remains
    retained inactive requirement evidence and does not reject the row.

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
    channel: Literal["objective", "inequality", "equality"],
) -> FloatArray:
    """Derive finite solver values from nonrejected response rows.

    Evaluate the mapper only on usable rows. The performance score has one output column.
    Infer any mapper's unknown output width from an empty batch.
    Rejected rows use objective/inequality placeholders of one
    and equality placeholders of zero; the separate rejection inequality remains authoritative.
    Allow inactive negative infinity only in inequalities. Any other nonfinite mapper result
    is an error rather than a model rejection signal.

    Inequality values pass through ``finite_solver_residuals``, which replaces negative
    infinity with -1, so every returned value is finite.

    Parameters
    ----------
    cache : _ResponseCache
        Shared response cache; it records the output width of each channel.
    response : ResponseRecord
        Mapping response of the requested design rows.
    mapper : Callable[[FloatArray, FloatArray], FloatArray | float]
        Mapper ``(performance, physical_feasibility) -> values`` for usable rows.
    channel : {"objective", "inequality", "equality"}
        Solver channel of the mapped values.

    Returns
    -------
    FloatArray
        Finite values, shape (n_rows, n_columns). Objective values have at least one column.

    Raises
    ------
    ValueError
        The mapper output does not have one row per usable design, changes its width, or holds
        a value that the channel does not allow.
    """
    usable = ~_rejected_rows(response)
    count = int(np.count_nonzero(usable))
    width = cache.mapper_widths.get(channel)
    if count == 0 and width is not None:
        values = np.empty((0, width))
    else:
        values = as_float_array(
            mapper(response.performance[usable], response.physical_feasibility[usable]),
            name=f"mapped {channel}",
        )
        if values.ndim == 0 and count in (0, 1):
            values = np.full((count, 1), float(values))
        elif values.ndim == 1:
            if count == 0 and values.size == 0:
                values = values.reshape(0, 1) if channel == "objective" else values.reshape(0, 0)
            elif count == 1:
                values = values.reshape(1, -1)
            elif values.size == count:
                values = values.reshape(count, 1)
        if values.ndim != 2 or values.shape[0] != count:
            raise ValueError(f"mapped {channel} must return one row per usable design.")
        if channel == "objective" and values.shape[1] == 0:
            raise ValueError("mapped objective must contain at least one output column.")
        if (
            np.any(np.isnan(values))
            or np.any(np.isposinf(values))
            or (channel != "inequality" and np.any(np.isneginf(values)))
        ):
            raise ValueError(f"mapped {channel} must return finite values for usable designs.")
        if width is not None and values.shape[1] != width:
            raise ValueError(f"mapped {channel} must preserve its declared output width.")
        cache.mapper_widths[channel] = values.shape[1]
    if channel == "inequality":
        values = finite_solver_residuals(values)
    result = np.full((len(usable), values.shape[1]), 0.0 if channel == "equality" else 1.0)
    result[usable] = values
    return result


def _qualify_rejection_evidence(
    cache: _ResponseCache, result: OptimizationResult
) -> OptimizationResult:
    """Keep explicit rejection authoritative after callback-accounted solver qualification.

    Ordinary routes already qualify their final domain and mapped constraints through callback
    accounting. Bayesian routes reuse their selected observation's residuals. Inspect the
    unweighted rejection column independently of a Bayesian tolerance override. Do not query a
    noisy model again or combine a historical objective with a fresh constraint observation.

    Parameters
    ----------
    cache : _ResponseCache
        Shared response cache; it holds the last served response.
    result : OptimizationResult
        Qualified solver result.

    Returns
    -------
    OptimizationResult
        ``result`` unchanged, or a copy with ``feasible`` and ``success`` False and status
        INFEASIBLE when the model explicitly rejected the returned design. A Bayesian copy also
        sets ``useful_completion`` False.
    """
    rejected = False
    if isinstance(result, BayesianOptimizationResult):
        rejected = bool(result.selected_constraints.inequality[0, -1] > 0.0)
    elif cache.last_served_free is not None and np.array_equal(
        cache.last_served_free, result.point.reshape(1, -1)
    ):
        assert cache.last_served_record is not None
        rejected = bool(_rejected_rows(cache.last_served_record)[0])
    if not rejected:
        return result
    # Rejection of the solver design also qualifies the solver run as INFEASIBLE.
    # A design from best-feasible selection would keep the termination of the solver run.
    qualified = replace(
        result,
        feasible=False,
        success=False,
        status=OptimizationStatus.INFEASIBLE,
        solver_status=OptimizationStatus.INFEASIBLE
        if result.solver_status is result.status
        else result.solver_status,
        message="The selected model observation explicitly rejects the design.",
    )
    if isinstance(qualified, BayesianOptimizationResult):
        qualified = replace(qualified, useful_completion=False)
    return qualified


def _workflow_inputs(
    initial_design: object,
    lower: object,
    upper: object,
    fixed_variables: object | None,
) -> tuple[FloatArray, Bounds, np.ndarray]:
    """Validate and return one initial design, full bounds, and the fixed-coordinate mask.

    Require one initial design, a matching boolean fixed mask, and at least one free coordinate.
    Accept bounds for the full design or only its free coordinates, then require the initial design
    inside full bounds. Free-only bounds fix the other full-coordinate limits at their initial
    values.

    Parameters
    ----------
    initial_design : object
        One full design, shape (n_variables,) or (1, n_variables).
    lower, upper : object
        Bounds of every variable or of the free variables only.
    fixed_variables : object | None
        Boolean mask, shape (n_variables,), or None for no fixed variable.

    Returns
    -------
    initial : FloatArray
        Initial design, shape (1, n_variables).
    bounds : Bounds
        Full bounds that contain ``initial``.
    fixed : np.ndarray
        Boolean fixed-coordinate mask, shape (n_variables,).

    Raises
    ------
    TypeError
        The mask is not one boolean per variable.
    ValueError
        There is not exactly one initial design, every variable is fixed, the bounds have
        another length, or the initial design lies outside the bounds.
    """
    initial = as_points(initial_design, name="initial_design")
    if initial.shape[0] != 1:
        raise ValueError("mapped optimization requires exactly one initial design.")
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
    if not bool(bounds.contains(initial)[0]):
        raise ValueError("initial_design must lie inside the supplied bounds.")
    return initial, bounds, fixed


def _deficit_score(deficits: FloatArray, weight: object) -> FloatArray:
    """Aggregate positive normalized deficits into one score per sample.

    Return the default weighted deficit score with at least one performance requirement.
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
        Score per row from :func:`designopt.core.evaluation.deficit_to_label_score`, shape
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

    Broadcast one finite positive weight or validate one such value per requested output column.
    Positive weights preserve the residual sign and therefore preserve the feasibility convention.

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
