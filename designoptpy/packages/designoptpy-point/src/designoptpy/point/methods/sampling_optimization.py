# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate designs and select the lowest scalar objective among feasible rows.

The function returns the selected design, counts, retained batch-incumbent (best candidate so
far) records, and, by default, every evaluated design with its scalar value and constraint
residuals. A row is feasible when its objective is finite, its constraint residuals satisfy
their tolerances, and the row lies in the design domain (inside the bounds, with integer values
in the integer coordinates). When no row is feasible, the function returns the lowest sampled
objective with infeasibility evidence. The first evaluated row supplies initial_point and
initial_objective_value.

The algorithm has two steps:

1. The function chooses the row source once: the supplied ``points``, or the initial designs
   followed by generated rows. It validates supplied points once. By default, every supplied
   point must lie inside the bounds, and integer coordinates are rounded to the problem's
   feasible lattice. With outside_points="sweep", every supplied point is evaluated exactly as
   supplied, without clipping or integer rounding. The function keeps at most the first
   ``max_evaluations`` rows. Generated rows come from one sampler call for all rows before the
   loop (the default), or, with ``lazy_sampling=True``, from one sampler call per batch just
   before that batch is evaluated (lazy sampling).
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

Lazy sampling changes only when rows are generated. The default uniform sampler draws one value
per coordinate in row order, so its lazy batches hold exactly the rows of one eager call. A
custom or stratified sampler, such as a Latin hypercube, builds its own design in each call, so
per-batch calls can give another row set. A threshold or callback stop then leaves the later
batches ungenerated: the sampler does no work for them, and no memory holds them.

Success requires a feasible sample at or below an active objective_threshold (status
OBJECTIVE_THRESHOLD). Processing ``max_evaluations`` rows without success is a budget stop
(MAX_EVALUATIONS). Processing every supplied point, fewer than ``max_evaluations``, without success
reports EVALUATIONS_COMPLETED. Both have success False; ``feasible`` True then marks a usable
incumbent. Success does not certify stationarity or a global optimum.
Stationarity requires no first-order objective decrease in a feasible direction.

The result records the processing position of the returned design in
``selected_observation_index`` and its constraint residuals in ``selected_constraints``. The
accounting boundary qualifies the returned design from that observation, so final qualification
spends no extra constraint row and pairs the reported objective with the constraint residuals of
the same observation. ``retain_populations=False`` drops the arrays of every evaluated row and
keeps only this selected observation, so the result memory does not grow with the row count.

When the problem ``evaluation_budget`` denies a batch, the run stops with MAX_EVALUATIONS and the
incumbent of the completed batches, and the message names the denied callback kind. A denied
first batch leaves no observation: the result holds the first planned row with a NaN objective,
empty evaluated arrays, ``selected_observation_index=None``, and ``n_iterations=0``. A zero
``max_evaluations`` also leaves no observation: the run calls no model and no sampler and
reports MAX_EVALUATIONS with a placeholder design and a NaN objective.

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
from typing import Any

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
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

    The default max_evaluations=1000 caps the processed rows of both generated and explicit
    sampling; zero evaluates nothing. Explicit points replace the initial sample set; the solver
    validates all of them, then keeps the first max_evaluations rows. The default
    outside_points='reject' requires explicit designs inside the bounds. objective_threshold
    defaults to negative infinity, which disables threshold stopping. If batch_size is omitted,
    each batch has ceil(sqrt(sample_count)) rows. By default the solver generates the complete
    candidate set with one sampler call before evaluating batches; ``lazy_sampling=True``
    generates the rows of each batch just before the batch is evaluated. Retained batch history
    and stop callbacks observe completed evaluations rather than speculative candidates.

    Attributes
    ----------
    history_limit : int | None
        Maximum retained iteration records after stride thinning; None retains all selected records.
        A positive integer when supplied.
    history_stride : int
        The history retains the first, latest, and each stride-th iteration; one keeps the
        full trace. Stop callbacks still observe every completed iteration. A positive integer.
    max_evaluations : int
        Maximum processed sample rows, a nonnegative integer, default 1000. Zero evaluates
        nothing and calls no sampler. Generated sampling plans exactly this many rows. An explicit
        point set longer than this cap is truncated to its first max_evaluations rows: the run is
        cheaper, but the later points are not searched.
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
    lazy_sampling : bool
        Generate the rows of each batch just before the batch is evaluated; default False.
        Applies to generated rows only, so explicit ``points`` raise ValueError. Each batch first
        takes the remaining initial-design rows; the sampler then supplies the missing rows of
        the batch, and a batch that the initial designs fill makes no sampler call. The default
        uniform sampler draws one value per coordinate in row order, so lazy batches give
        exactly the rows of one eager call. A custom or stratified sampler is called once per
        batch with that batch's missing row count, so it can return another row set.
        Tradeoff: a threshold or callback stop leaves later rows ungenerated (less memory and no
        sampler work for them); the generator stops earlier.
    retain_populations : bool
        Whether the result keeps the arrays of every evaluated row (``evaluated_points``,
        ``evaluated_objectives``, ``evaluated_constraints``); default True. False keeps only the
        selected observation, the first observation, the counts, the status, and the
        batch-incumbent history, so the result memory does not grow with the row count. Counts
        and decisions do not depend on it.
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
    lazy_sampling: bool = False
    retain_populations: bool = True

    def __post_init__(self) -> None:
        """Validate sampling controls and freeze caller-supplied arrays and mappings.

        The method rejects invalid budgets, shapes, callback types, and random generators.
        It permits infinite objective thresholds: negative infinity disables the early stop and
        positive infinity accepts the first feasible batch. It rejects lazy sampling of explicit
        points, because explicit points supply every row and lazy sampling would have no effect.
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
            A sampling control has an unsupported type, shape, or value, or ``lazy_sampling``
            is True with explicit ``points``.
        """
        _normalize_real_fields(self)
        object.__setattr__(
            self,
            "outside_points",
            parse_choice(self.outside_points, ("reject", "sweep"), name="outside_points"),
        )
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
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
        if not isinstance(self.lazy_sampling, bool):
            raise TypeError("lazy_sampling must be a boolean.")
        if self.lazy_sampling and self.points is not None:
            raise ValueError(
                "lazy_sampling applies to generated rows; explicit points supply every row."
            )
        if not isinstance(self.retain_populations, bool):
            raise TypeError("retain_populations must be a boolean.")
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
    evolution; SamplingOptions holds no sampler. The function validates every supplied point and
    keeps at most ``max_evaluations`` rows. Generated rows come from one sampler call for all rows
    before complete-batch evaluation, or, with ``options.lazy_sampling``, from one sampler call
    per batch just before that batch. Any threshold above negative infinity is active. The method
    compares observations directly and does not certify global optimality.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem containing the objective, constraints, bounds, and initial design.
    options : SamplingOptions | None
        Sample count, batching, objective threshold, row generation, retention, and random
        generator. If omitted, the function uses :class:`SamplingOptions` defaults.
    sampling_function : SamplingFunction | None
        Optional ``(problem, remaining_count, rng, sampling_options) -> designs`` callback
        that generates the candidate rows after the initial designs. The callback returns
        ``remaining_count`` finite rows with one column per design variable. With lazy sampling,
        ``remaining_count`` is the positive missing row count of one batch. If omitted, the
        function samples uniformly within the finite bounds. Explicit ``options.points`` replace
        sampling.
    sampling_options : Mapping[str, object] | None
        Dictionary-like option names and values passed as the sampling callback's fourth
        argument; omitted means an empty mapping.

    Returns
    -------
    SamplingResult
        Best feasible design, or the sample objective minimum when none is feasible.
        The result includes counts, best-so-far batch records, the selected observation
        (``selected_observation_index`` and ``selected_constraints``), and, unless
        ``retain_populations`` is False, the evaluated designs, objectives, and constraints.
        ``success`` is True only for OBJECTIVE_THRESHOLD. Processing ``max_evaluations`` rows
        reports MAX_EVALUATIONS; processing every supplied point, fewer than the cap, reports
        EVALUATIONS_COMPLETED. Both have ``success`` False; ``feasible`` tells whether the
        design is usable. A batch that ``problem.evaluation_budget`` denies also ends the run
        with MAX_EVALUATIONS and the incumbent of the completed batches; a denied first batch
        returns the first planned row with a NaN objective and no observation. A zero
        ``max_evaluations`` calls no model and no sampler and returns MAX_EVALUATIONS with
        ``n_iterations=0``, a NaN objective, no observation, and ``feasible=None``. Its design is
        a placeholder: the first supplied point after the domain policy (explicit points), or the
        projected bound midpoint ``project(0.5 * lower + 0.5 * upper)`` (generated rows).

    Raises
    ------
    TypeError
        ``sampling_function`` is not callable, or ``sampling_options`` is not a mapping with
        string keys.
    ValueError
        A supplied point lies outside the bounds under ``outside_points="reject"``, generated
        sampling has infinite bounds or more initial designs than ``max_evaluations``, or the
        sampler returns another shape or a non-finite value.
    """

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
    sampler_arguments = {} if sampling_options is None else dict(sampling_options)
    dimension = problem.bounds.dimension

    def generated_rows(count: int) -> FloatArray:
        """Return ``count`` validated rows from the uniform sampler or the supplied sampler.

        Parameters
        ----------
        count : int
            Number of rows to generate, nonnegative.

        Returns
        -------
        FloatArray
            Finite generated rows, shape (count, n_variables), before projection.

        Raises
        ------
        ValueError
            The supplied sampler returns another shape or a non-finite value.
        """
        if sampling_function is None:
            return generator.uniform(
                problem.bounds.lower, problem.bounds.upper, size=(count, dimension)
            )
        sampled = as_float_array(
            sampling_function(problem, count, generator, sampler_arguments), name="sampler"
        )
        if sampled.shape != (count, dimension):
            raise ValueError(
                "sampling_function must return remaining_count rows and one column "
                "per design variable."
            )
        if not np.all(np.isfinite(sampled)):
            raise ValueError("sampling_function returned non-finite values.")
        return sampled

    # Step 1: Choose and validate the row source once. The eager sources hold every planned row
    # in ``points``. Lazy sampling generates each batch in the loop and keeps ``points`` None.
    points: FloatArray | None
    if options.points is not None:
        # Validate every supplied point with the domain policy, then keep the first rows.
        supplied = as_points(options.points, dimension=dimension)
        if options.outside_points == "reject" and not np.all(problem.bounds.contains(supplied)):
            raise ValueError(
                "points must lie inside bounds; set outside_points='sweep' for an explicit sweep."
            )
        # A sweep evaluates its rows as supplied; the feasibility test marks off-domain rows.
        if problem.has_integer_variables and options.outside_points == "reject":
            supplied = problem.project(supplied)
        placeholder = supplied[0].copy()
        points = supplied[: options.max_evaluations]
    else:
        if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
            np.isfinite(problem.bounds.upper)
        ):
            raise ValueError("random sampling requires finite bounds.")
        if problem.initial_design.shape[0] > options.max_evaluations:
            raise ValueError("initial designs cannot exceed max_evaluations.")
        # Halve each bound before the sum: 0.5 * (lower + upper) overflows for finite bounds
        # near the float64 limit, and the placeholder must be finite.
        midpoint = 0.5 * problem.bounds.lower + 0.5 * problem.bounds.upper
        placeholder = problem.project(midpoint.reshape(1, -1))[0]
        if options.lazy_sampling or options.max_evaluations == 0:
            points = None
        else:
            remaining = options.max_evaluations - problem.initial_design.shape[0]
            points = problem.project(np.vstack((problem.initial_design, generated_rows(remaining))))
    if options.max_evaluations == 0:
        # A zero budget permits no evaluated row: no model and no sampler runs. The placeholder
        # has a NaN objective, so the accounting boundary reports feasible=None.
        return _unobserved_result(
            problem,
            placeholder,
            "max_evaluations=0 permits no evaluated row.",
            EvaluationCounts(),
            options.retain_populations,
            initial_rng_state,
        )
    sample_count = options.max_evaluations if points is None else points.shape[0]
    batch_size = options.batch_size or max(1, int(np.ceil(np.sqrt(sample_count))))
    # Any threshold above negative infinity is active; positive infinity accepts the first
    # batch that contains a feasible design.
    threshold_active = options.objective_threshold > -np.inf
    evaluator = ObjectiveEvaluator(problem)
    # Per-batch chunks of the retained arrays; they are joined once after the loop.
    point_parts: list[FloatArray] = []
    objective_parts: list[FloatArray] = []
    inequality_parts: list[FloatArray] = []
    equality_parts: list[FloatArray] = []
    tolerances: tuple[FloatArray | float | None, FloatArray | float | None] = (None, None)
    evaluated_count = 0
    # The incumbent keeps its own copy of the design, value, and constraint row, so the loop
    # never needs the rows of earlier batches.
    best_index = 0
    best_feasible = False
    best_point = placeholder
    best_value = float("nan")
    best_constraints = ConstraintValues.empty(0)
    initial_point = placeholder
    initial_value = float("nan")
    first_planned_row = placeholder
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
        if points is not None:
            batch = points[start:end]
        else:
            # Lazy sampling: the remaining initial-design rows first, then one sampler call for
            # the missing rows of this batch. A batch that the initial designs fill makes no call.
            initial_rows = problem.initial_design[start:end]
            missing = end - start - initial_rows.shape[0]
            batch = problem.project(
                np.vstack((initial_rows, generated_rows(missing))) if missing else initial_rows
            )
        if start == 0:
            first_planned_row = batch[0].copy()
        # A batch that the problem evaluation budget denies adds no observation. The run then
        # stops with the incumbent of the completed batches.
        try:
            # The merits and the constraint values of the same callback batch, without
            # per-row decomposition records.
            values, batch_values = evaluator.values_and_constraints(batch)
        except EvaluationBudgetExceededError as error:
            status = OptimizationStatus.MAX_EVALUATIONS
            budget_message = (
                f"The evaluation budget denied the next {error.callback_kind} batch of "
                f"{error.requested_rows} rows."
            )
            break
        if options.retain_populations:
            point_parts.append(batch.copy())
            objective_parts.append(values)
            inequality_parts.append(batch_values.inequality)
            equality_parts.append(batch_values.equality)
            tolerances = (batch_values.inequality_tolerance, batch_values.equality_tolerance)
        if start == 0:
            initial_point, initial_value = batch[0].copy(), float(values[0])
        evaluated_count = end
        # A feasible row has a finite objective, satisfies its residual tolerances, and lies in
        # the design domain. A positive-infinity merit (barrier rejection) cannot qualify.
        # Outside sweep rows and non-integer values in integer coordinates are diagnostics only.
        feasible = batch_values.feasible() & problem.domain_contains(batch) & np.isfinite(values)
        valid = feasible if np.any(feasible) else np.ones(end - start, dtype=bool)
        candidates = np.flatnonzero(valid)
        candidate = int(candidates[np.argmin(values[valid])])
        candidate_feasible = bool(feasible[candidate])
        if (
            start == 0
            or (candidate_feasible and not best_feasible)
            or (candidate_feasible == best_feasible and values[candidate] < best_value)
        ):
            best_index = start + candidate
            best_feasible = candidate_feasible
            best_point = batch[candidate].copy()
            best_value = float(values[candidate])
            best_constraints = batch_values.row(candidate)
        history.append(
            IterationRecord(
                iteration=iteration,
                point=best_point.copy(),
                objective_value=best_value,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break
        if threshold_active and best_feasible and best_value <= options.objective_threshold:
            status = OptimizationStatus.OBJECTIVE_THRESHOLD
            break
    if evaluated_count == 0:
        # The budget denied the first batch, so no observation exists. Return the first planned
        # row with an unavailable (NaN) objective; the accounting boundary reports feasible=None.
        return _unobserved_result(
            problem,
            first_planned_row,
            budget_message,
            EvaluationCounts(
                objective=evaluator.objective_evaluations,
                constraints=evaluator.constraint_evaluations,
            ),
            options.retain_populations,
            initial_rng_state,
        )
    # Only a feasible threshold hit is a success; the threshold check above requires feasibility.
    # A budget or callback stop is never a success, even with a feasible incumbent.
    success = status is OptimizationStatus.OBJECTIVE_THRESHOLD
    retained = options.retain_populations
    return SamplingResult(
        problem=problem,
        point=best_point,
        objective_value=best_value,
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
        initial_point=initial_point,
        initial_objective_value=initial_value,
        history=tuple(history),
        evaluated_points=np.vstack(point_parts) if retained else None,
        evaluated_objectives=np.concatenate(objective_parts) if retained else None,
        evaluated_constraints=(
            ConstraintValues(
                np.vstack(inequality_parts),
                np.vstack(equality_parts),
                inequality_tolerance=tolerances[0],
                equality_tolerance=tolerances[1],
            )
            if retained
            else None
        ),
        selected_constraints=best_constraints,
        selected_observation_index=best_index,
        initial_rng_state=initial_rng_state,
    )


def _unobserved_result(
    problem: OptimizationProblem,
    point: FloatArray,
    message: str,
    counts: EvaluationCounts,
    retain_populations: bool,
    initial_rng_state: Mapping[str, Any] | None,
) -> SamplingResult:
    """Return the MAX_EVALUATIONS result of a sampling run without any evaluated row.

    A zero ``max_evaluations`` or a budget denial of the first batch leaves no observation. The
    result holds ``point`` as a placeholder with a NaN objective (not a number, the unavailable
    value), ``selected_observation_index=None``, zero completed iterations, and zero-row
    evidence. The NaN objective tells the accounting boundary that no evaluated design exists,
    so it runs no constraint query and reports ``feasible=None``.

    Parameters
    ----------
    problem : OptimizationProblem
        Solved problem.
    point : FloatArray
        Placeholder design, shape (n_variables,): the first planned row of a denied batch, or
        the zero-budget placeholder.
    message : str
        Termination explanation.
    counts : EvaluationCounts
        Rows that the evaluator counted before the denial; zero for a zero budget. The
        accounting boundary replaces them with the counts at the callback boundary.
    retain_populations : bool
        True gives zero-row evaluated arrays; False gives None for them.
    initial_rng_state : Mapping[str, Any] | None
        Bit-generator state before the first draw, or None for explicit points.

    Returns
    -------
    SamplingResult
        Result with status MAX_EVALUATIONS, ``success`` False, and no observation.
    """
    return SamplingResult(
        problem=problem,
        point=point.copy(),
        objective_value=float("nan"),
        status=OptimizationStatus.MAX_EVALUATIONS,
        success=False,
        message=message,
        n_iterations=0,
        counts=counts,
        initial_point=point.copy(),
        initial_objective_value=float("nan"),
        evaluated_points=np.empty((0, problem.bounds.dimension)) if retain_populations else None,
        evaluated_objectives=np.empty(0) if retain_populations else None,
        evaluated_constraints=ConstraintValues.empty(0) if retain_populations else None,
        selected_constraints=ConstraintValues.empty(0),
        selected_observation_index=None,
        initial_rng_state=initial_rng_state,
    )
