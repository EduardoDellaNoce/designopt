"""Evaluate designs and select the lowest scalar objective among callback-feasible rows.

Return evaluated designs, scalar values, constraint residuals, counts, and retained batch-incumbent
(best candidate so far) records. When no row is callback-feasible, return the lowest sampled
objective with infeasibility evidence. Explicit points replace the generated-sampling
max_evaluations budget. By default, require explicit points inside the bounds. With
outside_points="sweep", evaluate continuous outside points without clipping or a separate
bound-feasibility filter. Project integer designs to the problem's feasible lattice. The first
evaluated row supplies initial_point and initial_objective_value.

Generate all required candidates before evaluation and process them in batches.
Check a finite objective_threshold only after a complete batch.
The last batch can include rows after the first threshold hit.
When batch_size is omitted, use one batch without a finite threshold and a
square-root-sized batch with one.
This direct comparison uses no gradients or population-update model.
Success requires a feasible sample at or below a finite objective_threshold
(status OBJECTIVE_THRESHOLD). Evaluating every planned sample is a budget stop:
it reports MAX_EVALUATIONS with success False, and ``feasible`` True then marks a
usable incumbent. Success does not certify stationarity or a global optimum.
Stationarity requires no first-order objective decrease in a feasible direction.

The feasible lattice is the set of integer-coordinate combinations allowed by the bounds.
An incumbent is the best candidate found so far.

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

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designopt.core.validation import validate_integer
from designopt.point._accounting import account_evaluations
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.options import _validate_rng
from designopt.point.problem import (
    ConstraintValues,
    OptimizationProblem,
    _normalize_real_fields,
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


@dataclass(frozen=True, slots=True, eq=False)
class SamplingOptions(ImmutableArrayRecord):
    """Configure generated or explicit sampling and complete-batch stopping.

    Default max_evaluations=1000 must be positive and controls generated rows only. Explicit points
    override this count and replace the initial sample set. Default outside_points='reject' requires
    explicit designs inside the bounds. objective_threshold defaults to negative infinity, disabling
    threshold stopping. If batch_size is omitted, use all rows without a finite threshold and
    ceil(sqrt(sample_count)) with one. Generate the complete candidate set before evaluating
    batches. Retained batch history and stop callbacks observe completed evaluations rather than
    speculative candidates.

    Attributes
    ----------
    history_limit : int | None
        Maximum retained iteration records after stride thinning; None retains all selected records.
        A positive integer when supplied.
    history_stride : int
        Retain the first, latest, and each stride-th iteration; one keeps the
        full trace. Stop callbacks still observe every completed iteration. A positive integer.
    max_evaluations : int
        Maximum objective rows for generated sampling. Explicit points override this budget.
    batch_size : int | None
        Maximum callback rows per batch. If None, use all rows without a
        finite threshold and ceil(sqrt(sample_count)) with a finite threshold.
    objective_threshold : float
        Objective value at or below which sampling stops early.
        Any value except NaN; negative infinity disables the early stop.
    points : FloatArray | None
        Explicit designs overriding max_evaluations. The initial result record
        is the first evaluated row. Integer designs are projected to their lattice.
    outside_points : str
        "reject" requires supplied points inside bounds before evaluation;
        "sweep" permits outside continuous points without projection.
    rng : Generator | int | None
        Random generator of the generated points: a NumPy Generator, a nonnegative integer
        seed, or None for fresh operating-system entropy. Explicit ``points`` draw nothing.
    stop_callback : StopCallback | None
        Optional callback called after each iteration. Return true to request termination.
    """

    outside_points: str = "reject"
    history_stride: int = 1
    history_limit: int | None = None
    max_evaluations: int = 1000
    batch_size: int | None = None
    objective_threshold: float = -np.inf
    points: FloatArray | None = None
    rng: Generator | int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate sampling controls and freeze caller-supplied arrays and mappings.

        Reject invalid budgets, shapes, callback types, and random generators.
        Permit infinite objective thresholds because only finite thresholds enable stopping.
        Domain containment depends on the problem bounds and is checked by the solver.

        Raises
        ------
        TypeError, ValueError
            A sampling control has an unsupported type, shape, or value.
        """
        _normalize_real_fields(self)
        if self.outside_points not in ("reject", "sweep"):
            raise ValueError("outside_points must be reject or sweep.")
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        if np.isnan(self.objective_threshold):
            raise ValueError("objective_threshold must not be NaN.")
        if self.batch_size is not None:
            validate_integer(self.batch_size, "batch_size", minimum=1)
        if self.points is not None:
            points = as_float_array(self.points, name="points")
            if points.ndim not in (1, 2) or points.size == 0 or not np.all(np.isfinite(points)):
                raise ValueError("points must be a nonempty finite vector or matrix.")
        _validate_rng(self.rng)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SamplingResult(OptimizationResult):
    """Return all processed samples with aligned scalar objectives and constraint residuals.

    These arrays include the final completed batch before threshold or callback stopping. Batch
    history separately records the best candidate observed so far.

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


@account_evaluations
def sampling_optimization(
    problem: OptimizationProblem,
    *,
    options: SamplingOptions | None = None,
    sampling_function: SamplingFunction | None = None,
    sampling_options: Mapping[str, object] | None = None,
) -> SamplingResult:
    """Evaluate supplied or generated points and select the best callback-feasible objective.

    If no row is feasible, retain the unconstrained sample minimum with separate infeasibility
    evidence. A sampler receives ``(problem, remaining_count, rng, options)`` and returns exactly
    that many design rows. The sampler is a keyword argument of this function, as in the genetic
    algorithm and differential evolution; SamplingOptions holds no sampler. Generate all candidates
    before complete-batch evaluation and check only finite thresholds. The method compares
    observations directly and does not certify global optimality.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem containing the objective, constraints, bounds, and initial design.
    options : SamplingOptions | None
        Sample count, batching, objective threshold, and random generator.
        If omitted, use :class:`SamplingOptions` defaults.
    sampling_function : SamplingFunction | None
        Optional ``(problem, remaining_count, rng, sampling_options) -> designs`` callback
        that generates the candidate rows after the initial designs. Return
        ``remaining_count`` finite rows with one column per design variable. If omitted, sample
        uniformly within the finite bounds. Explicit ``options.points`` replace sampling.
    sampling_options : Mapping[str, object] | None
        Dictionary-like option names and values passed as the sampling callback's fourth
        argument; omitted means an empty mapping.

    Returns
    -------
    SamplingResult
        Best callback-feasible design, or the sample objective minimum when none is feasible.
        Include evaluated designs, objectives, constraints, counts, and best-so-far batch records.
        ``success`` is True only for OBJECTIVE_THRESHOLD. A completed sample set reports
        MAX_EVALUATIONS with ``success`` False; ``feasible`` tells whether its design is usable.
    """

    # Apply the configured domain policy to supplied points before model evaluation.
    options = SamplingOptions() if options is None else options
    # Convert the rng control once. Only generated points draw from it, so the result
    # records the state before the first draw only in that case.
    generator = np.random.default_rng(options.rng)
    initial_rng_state = (
        copy.deepcopy(generator.bit_generator.state) if options.points is None else None
    )
    if sampling_function is not None and not callable(sampling_function):
        raise TypeError("sampling_function must be callable when supplied.")
    if sampling_options is not None and (
        not isinstance(sampling_options, Mapping)
        or any(not isinstance(key, str) for key in sampling_options)
    ):
        raise TypeError("sampling_options must be a mapping with string keys when supplied.")
    sampler = sampling_function
    sampler_arguments = {} if sampling_options is None else dict(sampling_options)
    if options.points is not None:
        points = as_points(options.points, dimension=problem.bounds.dimension)
        if options.outside_points == "reject" and not np.all(problem.bounds.contains(points)):
            raise ValueError(
                "points must lie inside bounds; set outside_points='sweep' for an explicit sweep."
            )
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
            else as_float_array(
                sampler(problem, remaining, generator, sampler_arguments),
                name="sampler",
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
            source = next(
                record.constraints for record in records if record.constraints is not None
            )
            batch_values = ConstraintValues(
                inequality,
                equality,
                inequality_tolerance=source.inequality_tolerance,
                equality_tolerance=source.equality_tolerance,
            )
        inequality_parts.append(batch_values.inequality)
        equality_parts.append(batch_values.equality)
        evaluated_count = end
        feasible = batch_values.feasible()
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
        _retain_history(history, options.history_stride, options.history_limit)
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
    evaluated_constraints = ConstraintValues(
        np.vstack(inequality_parts),
        np.vstack(equality_parts),
        inequality_tolerance=batch_values.inequality_tolerance,
        equality_tolerance=batch_values.equality_tolerance,
    )
    # Only a feasible threshold hit is a success; the threshold check above requires feasibility.
    # A budget or callback stop is never a success, even with a feasible incumbent.
    success = status is OptimizationStatus.OBJECTIVE_THRESHOLD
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
                else "Evaluation budget exhausted."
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
        initial_rng_state=initial_rng_state,
    )
