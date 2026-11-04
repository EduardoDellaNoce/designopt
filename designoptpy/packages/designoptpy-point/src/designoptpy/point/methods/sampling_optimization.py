# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate designs and select the lowest scalar objective among feasible rows.

The function returns evaluated designs, scalar values, constraint residuals, counts, and retained
batch-incumbent (best candidate so far) records. A row is feasible when its objective is finite,
its constraint residuals satisfy their tolerances, and the row lies in the design domain (inside
the bounds, with integer values in the integer coordinates). When no row is feasible, the function
returns the lowest sampled objective with infeasibility evidence. The first evaluated row supplies
initial_point and initial_objective_value.

The algorithm has two steps:

1. The function chooses the row source once: the supplied ``points``, or the initial designs
   followed by rows from one sampler call. It validates the complete source once. By default,
   every supplied point must lie inside the bounds, and integer coordinates are rounded to the
   problem's feasible lattice. With outside_points="sweep", every supplied point is evaluated
   exactly as supplied, without clipping or integer rounding. The function keeps at most the
   first ``max_evaluations`` rows.
2. The function runs one batch loop. Each batch evaluates the objective and all constraints of
   its rows, updates the incumbent, and stops early when a feasible incumbent reaches an active
   objective threshold. Any threshold above negative infinity is active; positive infinity
   accepts the first batch that contains a feasible design.

Sweep rows outside the domain (outside the bounds, or with a fractional value in an integer
coordinate) are diagnostics, not candidates: they are evaluated and recorded but they are
infeasible, so a feasible inside row always takes priority and an outside row cannot satisfy the
threshold. The last batch can include rows after the first threshold hit. When batch_size is
omitted, each batch has ``ceil(sqrt(sample_count))`` rows, which gives progress records and stop
callback opportunities during long sweeps. This direct comparison uses no gradients or
population-update model.

Success requires a feasible sample at or below an active objective_threshold (status
OBJECTIVE_THRESHOLD). Processing ``max_evaluations`` rows without success is a budget stop
(MAX_EVALUATIONS). Processing every supplied point, fewer than ``max_evaluations``, without success
reports EVALUATIONS_COMPLETED. Both have success False; ``feasible`` True then marks a usable
incumbent. Success does not certify stationarity or a global optimum.
Stationarity requires no first-order objective decrease in a feasible direction.

The result records the row of the returned design in ``selected_observation_index``. The
accounting boundary qualifies the returned design from that observed row, so final qualification
spends no extra constraint row and pairs the reported objective with the constraint residuals of
the same observation. When the problem ``evaluation_budget`` denies a batch, the run stops with
MAX_EVALUATIONS and the incumbent of the completed batches, and the message names the denied
callback kind. A denied
first batch leaves no observation: the result holds the first planned row with a NaN objective,
empty evaluated arrays, ``selected_observation_index=None``, and ``n_iterations=0``.

The feasible lattice is the set of integer-coordinate combinations allowed by the bounds.
An incumbent is the best candidate found so far.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
... )
>>> from designoptpy.point import sampling_optimization, SamplingOptions
>>> result = sampling_optimization(problem, options=SamplingOptions(
...     points=np.array([[0.0], [0.5], [1.0], [1.5]]), batch_size=2,
... ))
>>> np.allclose(result.evaluated_objectives, [1.0, 0.25, 0.0, 0.25], atol=1e-12)
True
>>> np.allclose(result.point, [1.0], atol=1e-12)
True

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.options import _validate_rng
from designoptpy.point.problem import (
    ConstraintValues,
    OptimizationProblem,
    _normalize_real_fields,
    as_points,
)
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    IterationRecord,
    OptimizationStatus,
    SamplingResult,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class SamplingOptions(ImmutableArrayRecord):
    """Configure generated or explicit sampling and complete-batch stopping.

    The default max_evaluations=1000 must be positive and caps the processed rows of both
    generated and explicit sampling. Explicit points replace the initial sample set; the solver
    validates all of them, then keeps the first max_evaluations rows. The default
    outside_points='reject' requires explicit designs inside the bounds. objective_threshold
    defaults to negative infinity, which disables threshold stopping. If batch_size is omitted,
    each batch has ceil(sqrt(sample_count)) rows. The solver generates the complete candidate set
    before evaluating batches. Retained batch history and stop callbacks observe completed
    evaluations rather than speculative candidates.

    Attributes
    ----------
    history_limit : int | None
        Maximum retained iteration records after stride thinning; None retains all selected records.
        A positive integer when supplied.
    history_stride : int
        The history retains the first, latest, and each stride-th iteration; one keeps the
        full trace. Stop callbacks still observe every completed iteration. A positive integer.
    max_evaluations : int
        Maximum processed sample rows, a positive integer, default 1000. Generated sampling
        plans exactly this many rows. An explicit point set longer than this cap is truncated to
        its first max_evaluations rows: the run is cheaper, but the later points are not searched.
    batch_size : int | None
        Maximum callback rows per batch. If None, the batch size is
        ``ceil(sqrt(sample_count))``, independent of the threshold. A smaller batch can save
        evaluations after a useful candidate appears; a larger batch makes fewer callback calls.
    objective_threshold : float
        Objective value at or below which a feasible incumbent stops sampling after its batch.
        Any value except NaN. Negative infinity disables the early stop; positive infinity
        accepts the first batch that contains a feasible design (a finite objective).
    points : FloatArray | None
        Explicit designs to evaluate instead of generated rows. The initial result record is the
        first evaluated row. With outside_points="reject", integer coordinates are rounded to
        their lattice.
    outside_points : str
        "reject" requires supplied points inside bounds before evaluation and rounds their
        integer coordinates; "sweep" evaluates every supplied point exactly as supplied, without
        clipping or integer rounding. Sweep rows outside the bounds or with a fractional value in
        an integer coordinate are evaluated and recorded but are infeasible, so they cannot
        become the incumbent while an inside row is feasible and they cannot satisfy the
        threshold.
    rng : Generator | int | None
        Random generator of the generated points: a NumPy Generator, a nonnegative integer
        seed, or None for fresh operating-system entropy. Explicit ``points`` draw nothing.
    stop_callback : StopCallback | None
        Optional callback called after each iteration. A true return value requests termination.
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

        The method rejects invalid budgets, shapes, callback types, and random generators.
        It permits infinite objective thresholds: negative infinity disables the early stop and
        positive infinity accepts the first feasible batch.
        Domain containment depends on the problem bounds and is checked by the solver.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`SamplingOptions`.

        Returns
        -------
        None
            The method validates and initializes this SamplingOptions instance in place. It
            returns no value.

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
    """Evaluate supplied or generated points and select the best feasible objective.

    A row is feasible when its objective is finite, its constraint residuals satisfy their
    tolerances, and it lies in the design domain. If no row is feasible, the function retains the
    unconstrained sample minimum with separate infeasibility evidence. A sampler receives
    ``(problem, remaining_count, rng, options)`` and returns exactly that many design rows. The
    sampler is a keyword argument of this function, as in the genetic algorithm and differential
    evolution; SamplingOptions holds no sampler. The function validates every supplied point,
    keeps at most ``max_evaluations`` rows, and generates all candidates before complete-batch
    evaluation. Any threshold above negative infinity is active. The method compares
    observations directly and does not certify global optimality.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem containing the objective, constraints, bounds, and initial design.
    options : SamplingOptions | None
        Sample count, batching, objective threshold, and random generator.
        If omitted, the function uses :class:`SamplingOptions` defaults.
    sampling_function : SamplingFunction | None
        Optional ``(problem, remaining_count, rng, sampling_options) -> designs`` callback
        that generates the candidate rows after the initial designs. The callback returns
        ``remaining_count`` finite rows with one column per design variable. If omitted, the
        function samples uniformly within the finite bounds. Explicit ``options.points`` replace
        sampling.
    sampling_options : Mapping[str, object] | None
        Dictionary-like option names and values passed as the sampling callback's fourth
        argument; omitted means an empty mapping.

    Returns
    -------
    SamplingResult
        Best feasible design, or the sample objective minimum when none is feasible.
        The result includes evaluated designs, objectives, constraints, counts, and best-so-far
        batch records.
        ``success`` is True only for OBJECTIVE_THRESHOLD. Processing ``max_evaluations`` rows
        reports MAX_EVALUATIONS; processing every supplied point, fewer than the cap, reports
        EVALUATIONS_COMPLETED. Both have ``success`` False; ``feasible`` tells whether the
        design is usable. ``selected_observation_index`` identifies the evaluated row of the
        returned design. A batch that ``problem.evaluation_budget`` denies also ends the run
        with MAX_EVALUATIONS and the incumbent of the completed batches; a denied first batch
        returns the first planned row with a NaN objective and no observation.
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
    # Step 1: Choose and validate the row source once.
    if options.points is not None:
        # Validate every supplied point with the domain policy, then keep the first rows.
        points = as_points(options.points, dimension=problem.bounds.dimension)
        if options.outside_points == "reject" and not np.all(problem.bounds.contains(points)):
            raise ValueError(
                "points must lie inside bounds; set outside_points='sweep' for an explicit sweep."
            )
        # A sweep evaluates its rows as supplied; the feasibility test marks off-domain rows.
        if problem.has_integer_variables and options.outside_points == "reject":
            points = problem.project(points)
        points = points[: options.max_evaluations]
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
    batch_size = options.batch_size or max(1, int(np.ceil(np.sqrt(sample_count))))
    # Any threshold above negative infinity is active; positive infinity accepts the first
    # batch that contains a feasible design.
    threshold_active = options.objective_threshold > -np.inf
    # Outside sweep rows and non-integer values in integer coordinates are diagnostics only.
    in_domain = problem.domain_contains(points)
    evaluator = ObjectiveEvaluator(problem)
    objectives = np.full(sample_count, np.nan)
    inequality_parts: list[np.ndarray] = []
    equality_parts: list[np.ndarray] = []
    evaluated_count = 0
    best_index = 0
    best_feasible = False
    history: list[IterationRecord] = []
    # Without threshold success, the stop reason depends on whether the cap was reached.
    status = (
        OptimizationStatus.MAX_EVALUATIONS
        if sample_count == options.max_evaluations
        else OptimizationStatus.EVALUATIONS_COMPLETED
    )
    budget_message = ""
    # Step 2: One batch loop over the planned rows.
    for iteration, start in enumerate(range(0, sample_count, batch_size), start=1):
        end = min(start + batch_size, sample_count)
        # A batch that the problem evaluation budget denies adds no observation. The run then
        # stops with the incumbent of the completed batches.
        try:
            values, records = evaluator.evaluate(points[start:end])
        except EvaluationBudgetExceededError as error:
            status = OptimizationStatus.MAX_EVALUATIONS
            budget_message = (
                f"The evaluation budget denied the next {error.callback_kind} batch of "
                f"{error.requested_rows} rows."
            )
            break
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
        # A feasible row has a finite objective, satisfies its residual tolerances, and lies in
        # the design domain. A positive-infinity merit (barrier rejection) cannot qualify.
        feasible = batch_values.feasible() & in_domain[start:end] & np.isfinite(values)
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
            threshold_active
            and best_feasible
            and objectives[best_index] <= options.objective_threshold
        ):
            status = OptimizationStatus.OBJECTIVE_THRESHOLD
            break
    if evaluated_count == 0:
        # The budget denied the first batch, so no observation exists. Return the first planned
        # row with an unavailable (NaN) objective; the accounting boundary reports feasible=None.
        return SamplingResult(
            problem=problem,
            point=points[0].copy(),
            objective_value=float("nan"),
            status=status,
            success=False,
            message=budget_message,
            n_iterations=0,
            counts=EvaluationCounts(
                objective=evaluator.objective_evaluations,
                constraints=evaluator.constraint_evaluations,
            ),
            initial_point=points[0].copy(),
            initial_objective_value=float("nan"),
            evaluated_points=np.empty((0, problem.bounds.dimension)),
            evaluated_objectives=np.empty(0),
            evaluated_constraints=ConstraintValues.empty(0),
            selected_observation_index=None,
            initial_rng_state=initial_rng_state,
        )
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
        message={
            OptimizationStatus.OBJECTIVE_THRESHOLD: (
                "Objective threshold reached by a feasible point."
            ),
            OptimizationStatus.STOPPED: "Stopped by callback.",
            OptimizationStatus.MAX_EVALUATIONS: budget_message
            or "Evaluation budget max_evaluations exhausted.",
            OptimizationStatus.EVALUATIONS_COMPLETED: "All supplied points were evaluated.",
        }[status],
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
        selected_observation_index=best_index,
        initial_rng_state=initial_rng_state,
    )
