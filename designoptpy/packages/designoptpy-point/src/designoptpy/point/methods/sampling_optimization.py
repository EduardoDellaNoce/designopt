# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Direct sampling: evaluate designs and select the lowest objective among the feasible rows.

Sampling compares observed values only. It needs no gradient and no model, so it suits
nonsmooth, noisy, or discontinuous objectives, parameter sweeps, and baselines for other
solvers. It returns the best sampled row and certifies no optimum.

Here a row is feasible when its design is feasible, as :mod:`designoptpy.point.problem` defines
it, and its objective is finite. The incumbent (best candidate so far) is the lowest feasible
objective, or the lowest objective of all rows while none is feasible.

The algorithm has two steps:

1. Choose the row source once: the supplied ``points``, or the initial designs followed by
   generated rows. The generated rows come from one sampler call before the loop, or, with lazy
   sampling, from one sampler call per batch just before that batch.
2. Run one batch loop. Each batch evaluates the objective and all constraints of its rows,
   updates the incumbent, and stops early when a feasible incumbent reaches an active objective
   threshold. The last batch can therefore include rows after the first threshold hit.

Lazy sampling changes only when rows are generated. A threshold or callback stop then leaves the
later batches ungenerated: the sampler does no work for them, the random generator draws no
values for them, and no memory holds them. A sampler that builds a joint design in each call,
such as a Latin hypercube, can give another row set when it is called per batch.

A sweep evaluates the supplied points exactly as given. Its rows outside the domain are
diagnostics, not candidates: they are evaluated and recorded but infeasible. A feasible inside
row thus always takes priority, and an outside row cannot satisfy the threshold.

The returned design is one evaluated row. The final qualification uses the constraint residuals
observed together with its objective (``selected_constraints``). It thus spends no extra
constraint row, and it pairs the objective with the residuals of the same observation.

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
    """Options of :func:`sampling_optimization`.

    Attributes
    ----------
    max_evaluations : int, default=1000
        Largest number of processed rows, at least 0. Generated sampling plans exactly this many
        rows. A longer point set is cut to its first ``max_evaluations`` rows: the run is cheaper,
        but the later points are not searched. Zero evaluates nothing and calls no sampler.
    batch_size : int | None, default=None
        Largest number of rows per callback batch, at least 1. None uses ``ceil(sqrt(n))`` for
        ``n`` planned rows, which gives progress records and stop-callback calls during long
        sweeps. Tradeoff: a smaller batch can save evaluations after a good row appears; a
        larger batch makes fewer callback calls.
    objective_threshold : float, default=-inf
        A feasible incumbent at or below this value stops the run after its batch. Any value
        except NaN. Negative infinity disables the stop; positive infinity stops after the first
        batch that holds a feasible row.
    points : FloatArray | None, default=None
        Designs to evaluate instead of generated rows, a nonempty finite vector or matrix. The
        solver checks all of them before it cuts the set to ``max_evaluations`` rows.
    outside_points : {'reject', 'sweep'}, default="reject"
        ``'reject'`` requires ``points`` inside the bounds and rounds their integer coordinates
        (``problem.project``). ``'sweep'`` evaluates every point exactly as supplied, without
        clipping or rounding; its rows outside the domain are infeasible (see the module
        docstring).
    rng : Generator | int | None, default=None
        Random source of the generated rows: a NumPy Generator, an integer seed of at least 0, or
        None for fresh operating-system entropy. Explicit ``points`` draw nothing.
    lazy_sampling : bool, default=False
        True generates the rows of each batch just before the batch is evaluated. It applies to
        generated rows only, so explicit ``points`` raise ValueError. Each batch first takes the
        remaining initial designs, then calls the sampler for its missing rows; a batch that the
        initial designs fill makes no sampler call. The default uniform sampler draws one value per
        coordinate in row order, so it gives exactly the rows of one eager call. The module
        docstring states the tradeoff.
    retain_populations : bool, default=True
        True keeps the arrays of every evaluated row in the result. False keeps only the selected
        observation, the first observation, the counts, the status, and the iteration records. The
        retained history can still grow with the number of batches. Counts and decisions do not
        depend on it.
    history_stride : int, default=1
        Keep the first, the latest, and every ``history_stride``-th iteration record, at least 1.
    history_limit : int | None, default=None
        Keep at most this many of the most recent records, at least 1. None keeps all.
        ``stop_callback`` still sees every batch.
    stop_callback : StopCallback | None, default=None
        Called after each batch with the record of the incumbent. A True return stops the run with
        STOPPED.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain, or ``lazy_sampling`` is True
        with explicit ``points``.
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
        """Validate the fields; the class docstring states their domains and the errors."""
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
    """Evaluate supplied or generated designs and return the best feasible one.

    The module docstring explains the method and its limits.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with the objective, the constraints, the bounds, and the initial designs. Generated
        sampling needs finite bounds, and its initial designs are the first rows.
    options : SamplingOptions | None
        None uses ``SamplingOptions()``.
    sampling_function : SamplingFunction | None
        ``(problem, count, rng, sampling_options) -> designs``. It returns ``count`` finite rows
        with one column per design variable, for the rows after the initial designs. With lazy
        sampling, ``count`` is the missing row count of one batch, at least 1; otherwise it is at
        least 0. The solver projects the rows onto the domain (``problem.project``). None samples
        uniformly inside the bounds. Explicit ``options.points`` replace sampling.
    sampling_options : Mapping[str, object] | None
        Fourth argument of the sampler, a mapping with string keys. None passes an empty mapping.

    Returns
    -------
    SamplingResult
        The incumbent, the counts, one incumbent record per batch, the selected observation, and,
        with ``retain_populations``, every evaluated row. The first evaluated row gives
        ``initial_point`` and ``initial_objective_value``.
        :class:`~designoptpy.point.OptimizationStatus` defines each status. Processing
        ``max_evaluations`` rows without success gives MAX_EVALUATIONS; processing every supplied
        point, fewer than this cap, gives EVALUATIONS_COMPLETED. ``feasible`` then tells whether the
        design is usable. A batch that ``problem.evaluation_budget`` denies ends the run with
        MAX_EVALUATIONS, the incumbent of the completed batches, and a message that names the
        denied callback kind. A denied first batch or a zero ``max_evaluations`` leaves no
        observation: MAX_EVALUATIONS with ``n_iterations=0``, a NaN objective, and
        ``feasible=None``. The design is then the first planned row after a denial. A zero
        ``max_evaluations`` calls no model and no sampler, and its design is a placeholder: the
        first supplied point after the domain policy, or the projected bound midpoint
        ``project(0.5 * lower + 0.5 * upper)`` for generated rows.

    Raises
    ------
    TypeError
        ``sampling_function`` is not callable, or ``sampling_options`` is not a mapping with
        string keys.
    ValueError
        A point lies outside the bounds with ``outside_points='reject'``. Generated sampling has a
        nonfinite bound or more initial designs than ``max_evaluations``. The sampler returns
        another shape or a nonfinite value.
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
        """Return ``count`` checked rows from the uniform or the custom sampler, before projection.

        Raises
        ------
        ValueError
            The custom sampler returns another shape or a nonfinite value.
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
    """Return the MAX_EVALUATIONS result of a run without an evaluated row.

    A zero ``max_evaluations`` or a denied first batch leaves no observation. The result holds
    ``point`` as a placeholder with a NaN objective. The NaN tells the accounting boundary that no
    evaluated design exists, so it runs no constraint query and reports ``feasible=None``.
    ``counts`` holds the rows counted before the denial; the accounting boundary replaces them with
    its own counts. ``retain_populations`` selects zero-row arrays (True) or None (False).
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
