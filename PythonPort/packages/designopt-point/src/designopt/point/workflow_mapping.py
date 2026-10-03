"""Optimize measures and scores derived from bottom-up mapping responses.

Restore fixed design coordinates before calling the mapping and reuse the most recent identical
response.
The shared response cache avoids duplicate model work across objective and constraint requests.
Storing a response for reuse is caching; here, only the most recent identical request is reused.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np

from designopt.core.arrays import as_float_array
from designopt.core.evaluation import ScoreFunction, ScoreOptions, deficit_to_label_score
from designopt.point.problem import (
    Bounds,
    EvaluationBudget,
    FloatArray,
    NonlinearConstraints,
    OptimizationProblem,
    as_points,
)
from designopt.point.results import MultiobjectiveOptimizationResult
from designopt.point.workflow_contracts import (
    DeficitEvaluator,
    MappedOptimizationResult,
    ResponseMapping,
    ResponseRecord,
    SolverFunction,
    SolverOptions,
    _DeficitResponse,
    _MeasureResponse,
)
from designopt.point.workflow_dispatch import solve


def optimize_quantities_of_interest(
    mapping: ResponseMapping,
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
    Reuse an identical last response across callback output groups; retain records independently of
    that
    cache.

    Bottom-up mapping calculates model responses from design coordinates.
    The cache stores the last input and response so identical requests can reuse model work. This
    saved-result reuse is caching, limited here to the most recent input.

    Parameters
    ----------
    mapping : ResponseMapping
        Bottom-up response provider returning performance, physical-feasibility,
        and optional metadata for full design rows.
    initial_design : object
        Initial design point or starting population with one design per row.
    lower : object
        Per-variable lower bounds.
    upper : object
        Per-variable upper bounds.
    objective : Callable[[FloatArray, FloatArray], FloatArray | float]
        Objective callback evaluated at points with one sample per row.
    inequality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Optional response-to-inequality mapper; values ``<= 0`` are feasible.
    equality : Callable[[FloatArray, FloatArray], FloatArray | float] | None
        Optional response-to-equality mapper; zero values are feasible.
    fixed_variables : object | None
        Boolean mask with one entry per design variable; true entries stay fixed.
    solver : str | SolverFunction
        Optimization solver invoked by the workflow.
    options : SolverOptions | None
        Typed options for the selected solver, or a mapping for SciPy/custom
        solvers; solver defaults are used when omitted.
    response_retention : {"none", "metrics", "all"}, default="metrics"
        Retain no responses, first/final responses, or every uncached response.
        This control is independent of solver history and exact-last-call caching.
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
    """

    initial, bounds, fixed = _workflow_inputs(initial_design, lower, upper, fixed_variables)
    cache = _ResponseCache(
        mapping.response, initial, fixed, response_retention, maximum_response_records
    )

    def mapped_objective(free_points: FloatArray) -> FloatArray | float:
        """Evaluate the objective through the configured mapping.

        Restore fixed coordinates through the response cache and pass both measure channels to
        objective.
        The shared cache avoids reevaluating the mapping for repeated identical free-coordinate
        matrices.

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
        return objective(response.performance, response.physical_feasibility)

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
    evaluator: DeficitEvaluator,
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
    feasibility constraints.
    Use the default deficit scoring rules or supplied good and bad scoring callbacks.
    The score ranks performance while separate weighted physical residuals enforce feasibility.

    A deficit is a signed requirement residual: positive values violate a requirement, while
    negative values give satisfaction margins.
    A sequence supplies arguments by order; a dictionary-like mapping supplies arguments by name.

    Parameters
    ----------
    evaluator : DeficitEvaluator
        Provider of performance and physical-feasibility deficits with one sample per row.
    initial_design : object
        Initial design point or starting population with one design per row.
    lower : object
        Per-variable lower bounds.
    upper : object
        Per-variable upper bounds.
    performance_weight : object
        Strictly positive scalar or per-performance weight used in the deficit score.
    physical_feasibility_weight : object
        Strictly positive scalar or per-constraint multiplier for feasibility residuals.
    fixed_variables : object | None
        Boolean mask with one entry per design variable; true entries stay fixed.
    score_good, score_bad : callable or {"worst-case", "max"}, optional
        Custom scoring rule forwarded to
        :func:`designopt.core.evaluation.deficit_to_label_score` for
        satisfying and violating performance rows. The default score is the
        weighted Euclidean norm of violations for violating rows and the
        negative weighted geometric mean of margins for satisfying rows.
    score_good_options, score_bad_options : sequence or mapping, optional
        Positional or keyword arguments forwarded to the matching callback.
    solver : str | SolverFunction
        Optimization solver invoked by the workflow.
    options : SolverOptions | None
        Typed options for the selected solver, or a mapping for SciPy/custom
        solvers; solver defaults are used when omitted.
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
    """

    class EvaluatorMapping:
        """Describe callbacks used to map workflow evaluations.

        Forward mapping response requests to the supplied deficit evaluator.
        The adapter lets the score workflow reuse quantity optimization and its shared response
        cache.
        """

        def response(self, samples: FloatArray) -> object:
            """Evaluate and normalize the mapped model response.

            Return evaluator.evaluate(samples) without changing its response output groups.
            The quantity workflow then normalizes the returned deficit arrays and metadata.

            Parameters
            ----------
            samples : FloatArray
                Design points with one sample per row or recorded evaluations.

            Returns
            -------
            object
                Evaluator response exposing performance and physical-feasibility
                deficit arrays and optional metadata.
            """
            return evaluator.evaluate(samples)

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
        with -1.
        A finite negative residual marks a satisfied inactive solver constraint while retained
        response evidence keeps its original output value.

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
        weights = _weights(physical_feasibility_weight, physical.shape[1])
        # Keep inactive values in the response record.
        # Supply finite satisfied residuals to the solver.
        return np.where(np.isneginf(physical), -1.0, physical * weights)

    return optimize_quantities_of_interest(
        EvaluatorMapping(),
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
    )


class _ResponseCache:
    """Exact-last-call cache shared by mapped objectives and constraints.

    Retain the latest exact free-coordinate matrix and its reconstructed mapping response.
    Identical requests reuse the cached record. Different requests evaluate the mapping and increase
    model row counts.
    Retention policy controls saved records separately from the live cache.
    """

    def __init__(
        self,
        response: Callable[[FloatArray], object],
        initial: FloatArray,
        fixed: np.ndarray,
        retention: Literal["none", "metrics", "all"],
        maximum_records: int | None,
    ) -> None:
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
        self.history: list[ResponseRecord] = []
        self.retention = retention
        self.maximum_records = maximum_records
        self.number_of_evaluations = 0
        self.responses_truncated = False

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
        """Evaluate a full mapped response, reusing an exact last-call cache.

        Return the cached response for an identical free-coordinate matrix, or evaluate and
        normalize a new full response. This saved-result reuse is caching, limited here to the
        most recent input.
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
            return self.last_record
        designs = self.expand(free)
        performance, physical, metadata = _response_parts(self.response(designs), designs.shape[0])
        record = ResponseRecord(designs, performance, physical, metadata)
        self.last_free = free.copy()
        self.last_record = record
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


def _response_parts(
    value: object, sample_count: int
) -> tuple[FloatArray, FloatArray, object | None]:
    """Split a response object or tuple into performance and feasibility parts.

    Read performance, physical, and metadata fields or a one-, two-, or three-item response tuple.
    Normalize both response output groups to the requested sample count so later mappers receive
    aligned
    matrices.
    """
    if isinstance(value, _DeficitResponse):
        performance_raw = value.performance_deficit
        physical_raw = value.physical_feasibility_deficit
        metadata = value.metadata
    elif isinstance(value, _MeasureResponse):
        performance_raw = value.performance_measure
        physical_raw = value.physical_feasibility_measure
        metadata = value.metadata
    elif isinstance(value, tuple) and len(value) in (1, 2, 3):
        performance_raw = value[0]
        physical_raw = None if len(value) == 1 else value[1]
        metadata = value[2] if len(value) == 3 else None
    else:
        raise TypeError(
            "mapping response must be a one/two/three-item tuple or expose "
            "performance and physical fields."
        )
    performance = _response_array(performance_raw, sample_count, "performance")
    physical = _response_array(physical_raw, sample_count, "physical_feasibility")
    return performance, physical, metadata


def _response_array(value: object, sample_count: int, name: str) -> FloatArray:
    """Normalize a workflow response component to array with one sample per row form.

    Return a finite real response matrix with one row per sample.
    Treat None or an empty vector as a output group with zero columns and resolve a vector by sample
    count.
    Reject incompatible output shapes before an objective or constraint mapper consumes them.
    """
    if value is None:
        return np.empty((sample_count, 0), dtype=np.float64)
    array = as_float_array(value, name=name)
    if array.ndim == 0 and sample_count == 1:
        array = array.reshape(1, 1)
    elif array.ndim == 1:
        if array.size == 0:
            array = np.empty((sample_count, 0), dtype=np.float64)
        elif sample_count == 1:
            array = array.reshape(1, -1)
        elif array.size == sample_count:
            array = array.reshape(sample_count, 1)
    if array.ndim != 2 or array.shape[0] != sample_count:
        raise ValueError(f"{name} must return one row per design sample.")
    if np.any(np.isnan(array)) or np.any(array == np.inf):
        raise ValueError(f"{name} must not contain NaN or positive infinity.")
    return array.copy()


def _mapped_constraints(
    cache: _ResponseCache,
    inequality: Callable[[FloatArray, FloatArray], FloatArray | float] | None,
    equality: Callable[[FloatArray, FloatArray], FloatArray | float] | None,
) -> NonlinearConstraints | None:
    """Map raw responses to inequality and equality constraint arrays.

    Return None when both mapper callbacks are absent; otherwise create one combined nonlinear
    constraint provider.
    The combined callback uses the same cached mapping response as the objective.
    """
    if inequality is None and equality is None:
        return None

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
            else inequality(response.performance, response.physical_feasibility)
        )
        equality_values: FloatArray | float = (
            np.empty((points.shape[0], 0))
            if equality is None
            else equality(response.performance, response.physical_feasibility)
        )
        return inequality_values, equality_values

    return NonlinearConstraints(combined=combined)


def _workflow_inputs(
    initial_design: object,
    lower: object,
    upper: object,
    fixed_variables: object | None,
) -> tuple[FloatArray, Bounds, np.ndarray]:
    """Validate workflow inputs and return normalized options and bounds.

    Require one initial design, a matching boolean fixed mask, and at least one free coordinate.
    Accept bounds for the full design or only its free coordinates, then require the initial design
    inside full bounds.
    Free-only bounds fix the other full-coordinate limits at their initial values.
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
    """
    weights = as_float_array(value, name="weight").reshape(-1)
    if weights.size == 1:
        weights = np.full(size, weights[0])
    if weights.size != size or np.any(weights <= 0.0) or not np.all(np.isfinite(weights)):
        raise ValueError("deficit weights must be positive finite scalars or matching vectors.")
    return weights
