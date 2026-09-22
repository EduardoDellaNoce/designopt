"""Direct sampling with feasibility filtering and batched stopping.

Evaluate an explicit sweep or uniformly sampled designs, select the best
feasible scalar objective, and retain the best-so-far history. This method
does not move points using a gradient or population recurrence. An objective
threshold is checked after a complete batch, so the final batch can contain
evaluations beyond the first threshold hit.

Explicit continuous points form an evaluation sweep: they override the random
sampling budget and are not clipped to bounds. Integer designs are projected
to their feasible lattice. SamplingResult preserves evaluated points, scalar
values, and constraint residuals; history records the incumbent after each complete batch.
The first evaluated row supplies initial_point and initial_objective_value.

Examples
--------
>>> import numpy as np
>>> from designopt.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
... )
>>> from designopt.point import sampling_optimization, SamplingOptions
>>> result = sampling_optimization(problem, options=SamplingOptions(
...     points=np.array([[0.0], [0.5], [1.0], [1.5]]), batch_size=2,
... ))
>>> np.allclose(result.evaluated_objectives, [1.0, 0.25, 0.0, 0.25], atol=1e-12)
True
>>> np.allclose(result.point, [1.0], atol=1e-12)
True

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator, default_rng

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.options import _validate_integer
from designopt.point.problem import (
    ConstraintValues,
    FloatArray,
    OptimizationProblem,
    as_points,
)
from designopt.point.results import (
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True)
class SamplingOptions(ImmutableArrayRecord):
    """Brute-force/random sampling controls.

    Attributes
    ----------
    history_stride : int
        Retain the first, latest, and each stride-th iteration; one keeps the
        full trace. Stop callbacks still observe every completed iteration.
    max_evaluations : int
        Maximum objective rows for generated sampling. Explicit points override this budget.
    batch_size : int | None
        Number of points evaluated per batch, or ``None`` to evaluate all
        points in a single batch.
    objective_threshold : float
        Objective value at or below which sampling stops early.
    points : FloatArray | None
        Explicit evaluation sweep. Continuous points bypass projection and
        override max_evaluations; integer designs are projected to the feasible
        integer lattice. The initial result record is the first evaluated row.
    sampling_function : Callable[..., object] | None
        Custom function generating candidate points, used in place of the
        default sampler when supplied.
    sampling_options : Mapping[str, object] | None
        Keyword arguments forwarded to ``sampling_function``.
    generator : Generator | None
        NumPy Generator controlling stochastic operations; integer seeds are not accepted.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
    """

    history_stride: int = 1
    max_evaluations: int = 1000
    batch_size: int | None = None
    objective_threshold: float = -np.inf
    points: FloatArray | None = None
    sampling_function: Callable[..., object] | None = None
    sampling_options: Mapping[str, object] | None = None
    generator: Generator | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        _validate_integer(self.history_stride, "history_stride", 1)
        _validate_integer(self.max_evaluations, "max_evaluations", 1)
        if np.isnan(self.objective_threshold):
            raise ValueError("objective_threshold must not be NaN.")
        if self.batch_size is not None:
            _validate_integer(self.batch_size, "batch_size", 1)
        if self.points is not None:
            points = np.asarray(self.points, dtype=np.float64)
            if points.ndim not in (1, 2) or points.size == 0 or not np.all(np.isfinite(points)):
                raise ValueError("points must be a nonempty finite vector or matrix.")
        if self.sampling_function is not None and not callable(self.sampling_function):
            raise TypeError("sampling_function must be callable when supplied.")
        if self.sampling_options is not None:
            if not isinstance(self.sampling_options, Mapping):
                raise TypeError("sampling_options must be a mapping when supplied.")
            if any(not isinstance(key, str) for key in self.sampling_options):
                raise TypeError("sampling_options keys must be strings.")
        if self.generator is not None and not isinstance(self.generator, Generator):
            raise TypeError("generator must be a numpy.random.Generator when supplied.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class SamplingResult(OptimizationResult):
    """All samples and evaluations made by sampling optimization.

    Attributes
    ----------
    evaluated_points : FloatArray
        Evaluated sweep or sampled designs, shape (n_evaluated, n_variables).
    evaluated_objectives : FloatArray
        Evaluator scalar at each evaluated design, shape (n_evaluated,).
    evaluated_constraints : ConstraintValues
        Constraint residual rows aligned with evaluated_points.
    """

    evaluated_points: FloatArray
    evaluated_objectives: FloatArray
    evaluated_constraints: ConstraintValues


type SamplingFunction = Callable[
    [OptimizationProblem, int, Generator, Mapping[str, object]], object
]


def sampling_optimization(
    problem: OptimizationProblem,
    *,
    options: SamplingOptions | None = None,
    sampling_function: SamplingFunction | None = None,
    sampling_options: Mapping[str, object] | None = None,
) -> SamplingResult:
    """Evaluate supplied or sampled points and return the best feasible point.

    A sampler receives ``(problem, remaining_count, generator, options)`` and
    returns exactly ``remaining_count`` sample-major points.  Explicit keyword
    arguments override the corresponding values stored in :class:`SamplingOptions`.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : SamplingOptions | None
        Sample count, batching, objective threshold, and random-generator controls;
        :class:`SamplingOptions` defaults are used when omitted.
    sampling_function : SamplingFunction | None
        Callback used to generate candidate design points.
    sampling_options : Mapping[str, object] | None
        Keyword options forwarded to the sampling callback.

    Returns
    -------
    SamplingResult
        Best feasible sampled design, all evaluated points/objectives/
        constraints, evaluation counts, and retained best-so-far batch records.

    """

    # Explicit points intentionally form an evaluation sweep: continuous points
    # can lie outside bounds and override the random-sampling budget. Integer
    # metadata instead requests projection to the feasible integer lattice.
    options = SamplingOptions() if options is None else options
    generator = default_rng() if options.generator is None else options.generator
    sampler = options.sampling_function if sampling_function is None else sampling_function
    sampler_options = options.sampling_options if sampling_options is None else sampling_options
    sampler_arguments = {} if sampler_options is None else dict(sampler_options)
    if options.points is not None:
        points = as_points(options.points, dimension=problem.bounds.dimension)
        if problem.has_integer_variables:
            points = problem.project(points)
    else:
        if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
            np.isfinite(problem.bounds.upper)
        ):
            raise ValueError("random sampling requires finite bounds.")
        if problem.initial_design.shape[0] > options.max_evaluations:
            raise ValueError("initial designs cannot exceed max_evaluations.")
        remaining = options.max_evaluations - problem.initial_design.shape[0]
        sampled = (
            generator.uniform(
                problem.bounds.lower,
                problem.bounds.upper,
                size=(remaining, problem.bounds.dimension),
            )
            if sampler is None
            else np.asarray(
                sampler(problem, remaining, generator, sampler_arguments),
                dtype=np.float64,
            )
        )
        if sampled.shape != (remaining, problem.bounds.dimension):
            raise ValueError(
                "sampling_function must return remaining_count rows and one column "
                "per design variable."
            )
        if not np.all(np.isfinite(sampled)):
            raise ValueError("sampling_function returned non-finite values.")
        points = problem.project(np.vstack((problem.initial_design, sampled)))
    sample_count = points.shape[0]
    batch_size = options.batch_size or (
        sample_count
        if not np.isfinite(options.objective_threshold)
        else int(np.ceil(np.sqrt(sample_count)))
    )
    evaluator = ObjectiveEvaluator(problem)
    objectives = np.full(sample_count, np.nan)
    inequality_parts: list[np.ndarray] = []
    equality_parts: list[np.ndarray] = []
    evaluated_count = 0
    best_index = 0
    best_feasible = False
    history: list[IterationRecord] = []
    status = OptimizationStatus.MAX_EVALUATIONS
    for iteration, start in enumerate(range(0, sample_count, batch_size), start=1):
        end = min(start + batch_size, sample_count)
        values, records = evaluator.evaluate(points[start:end])
        objectives[start:end] = values
        batch_constraints = records[0].constraints
        if batch_constraints is None:
            batch_values = ConstraintValues.empty(end - start)
        else:
            inequality = np.vstack(
                [
                    record.constraints.inequality
                    for record in records
                    if record.constraints is not None
                ]
            )
            equality = np.vstack(
                [
                    record.constraints.equality
                    for record in records
                    if record.constraints is not None
                ]
            )
            batch_values = ConstraintValues(inequality, equality)
        inequality_parts.append(batch_values.inequality)
        equality_parts.append(batch_values.equality)
        evaluated_count = end
        feasible = batch_values.feasible(
            problem.constraints.tolerance if problem.constraints is not None else 0.0
        )
        valid = feasible if np.any(feasible) else np.ones(end - start, dtype=bool)
        candidates = np.flatnonzero(valid)
        candidate = int(candidates[np.argmin(values[valid])])
        candidate_feasible = bool(feasible[candidate])
        if (
            start == 0
            or (candidate_feasible and not best_feasible)
            or (candidate_feasible == best_feasible and values[candidate] < objectives[best_index])
        ):
            best_index = start + candidate
            best_feasible = candidate_feasible
        history.append(
            IterationRecord(
                iteration=iteration,
                point=points[best_index].copy(),
                objective_value=float(objectives[best_index]),
            )
        )
        _retain_history(history, options.history_stride)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break
        if (
            np.isfinite(options.objective_threshold)
            and best_feasible
            and objectives[best_index] <= options.objective_threshold
        ):
            status = OptimizationStatus.OBJECTIVE_THRESHOLD
            break
    evaluated_points = points[:evaluated_count].copy()
    evaluated_objectives = objectives[:evaluated_count].copy()
    evaluated_constraints = ConstraintValues(np.vstack(inequality_parts), np.vstack(equality_parts))
    if (
        status is OptimizationStatus.MAX_EVALUATIONS
        and not best_feasible
        and problem.constraints is not None
    ):
        status = OptimizationStatus.INFEASIBLE
    success = status is not OptimizationStatus.STOPPED and (
        best_feasible or problem.constraints is None
    )
    return SamplingResult(
        problem=problem,
        point=evaluated_points[best_index].copy(),
        objective_value=float(evaluated_objectives[best_index]),
        status=status,
        success=success,
        message=(
            "Objective threshold reached by a feasible point."
            if status is OptimizationStatus.OBJECTIVE_THRESHOLD
            else (
                "Stopped by callback."
                if status is OptimizationStatus.STOPPED
                else (
                    "No feasible point was found; returning the unconstrained sample minimum."
                    if status is OptimizationStatus.INFEASIBLE
                    else "Evaluation budget exhausted."
                )
            )
        ),
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
        ),
        initial_point=evaluated_points[0].copy(),
        initial_objective_value=float(evaluated_objectives[0]),
        history=tuple(history),
        evaluated_points=evaluated_points,
        evaluated_objectives=evaluated_objectives,
        evaluated_constraints=evaluated_constraints,
    )
