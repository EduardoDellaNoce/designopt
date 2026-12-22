# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bounded Nelder-Mead simplex search for a scalar objective.

Nelder-Mead compares objective values only, so it needs no derivatives. It suits nonsmooth or
noisy objectives with few variables, where gradient methods fail. It keeps a simplex: d + 1
vertices for d free coordinates. This geometric simplex is unrelated to the simplex method of
linear programming. Each update moves the worst vertex. The solver reflects it through the
centroid of the other vertices, then expands a good reflection, contracts a poor one, or shrinks
the simplex toward the best vertex.

This implementation adds bounds, which the classical method does not have:

- It normalizes each free coordinate to [0, 1] and leaves fixed coordinates out of the simplex.
- The initial simplex steps each free coordinate toward its farther bound.
- A trial outside the box is mirrored back inside, as many times as necessary.
- Mirroring can flatten the simplex, so that the vertex differences no longer span all free
  directions. This is rank loss. The solver then rebuilds coordinate vertices around the best
  vertex at the current scale, so that the search can still move in every direction.

Convergence requires both a small simplex and a small spread of its objective values. Neither
test uses derivatives, so convergence does not prove stationarity. A simplex can collapse onto a
point that is not a minimum.

Constraints act only through the merit of ``NelderMeadOptions.evaluation`` (penalty, barrier, and
multiplier terms), because the simplex compares merit values. With the default zero penalty, the
search ignores the constraints. Feasibility of the returned vertex is judged with its
constraint witness (see :mod:`designoptpy.point.results`). The witness makes the feasibility
report truthful; it does not make the search find a feasible design.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 0.3)**2,
...     initial_design=[1.0], lower=[0.0], upper=[1.0])
>>> result = nelder_mead(problem)
>>> bool(np.allclose(result.point, [0.3], atol=1e-5))
True
>>> result.history[0].simplex.flags.writeable
False
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    ConstrainedOptimizationResult,
    EvaluationBudgetExceededError,
    EvaluationCounts,
    IterationRecord,
    ObjectiveEvaluation,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class NelderMeadOptions(ImmutableArrayRecord):
    """Options of :func:`nelder_mead`.

    Attributes
    ----------
    max_iterations : int, default=500
        Largest number of simplex updates, at least 0.
    max_evaluations : int, default=10000
        Largest number of callback rows, at least 1. A design costs one objective row plus one
        row per nonlinear constraint callback. The initial simplex and the final feasibility
        check count too. Linear constraints cost no row.
    initial_step : float, default=0.05
        Offset of the initial vertices, as a fraction of each free bound width, in (0, 1].
    point_tolerance : float, default=1e-7
        Convergence tolerance of the largest normalized distance from the best vertex, finite and
        at least 0. This test and the ``objective_tolerance`` test must both pass.
    objective_tolerance : float, default=1e-10
        Convergence tolerance of the spread of the vertex values, finite and at least 0.
    reflection : float, default=1.0
        Reflection coefficient, finite and positive.
    expansion : float, default=2.0
        Expansion coefficient, finite and above ``max(1, reflection)``.
    contraction : float, default=0.5
        Contraction coefficient, in (0, 1).
    shrink : float, default=0.5
        Shrink coefficient, in (0, 1).
    history_stride : int, default=1
        Keep the first, the latest, and every ``history_stride``-th update record, at least 1.
        ``stop_callback`` still receives every update.
    history_limit : int | None, default=None
        Keep only this many of the most recent records, at least 1. None keeps all.
        ``n_iterations`` and the counts include every update either way.
    rank_check_interval : int, default=1
        Test for rank loss every k updates, and after every shrink or rebuild, at least 1.
        A test is a singular value decomposition, O(d**3) work for d free coordinates, while
        an update costs O(d**2). Tradeoff: k > 1 is faster, but it can find a flat simplex up
        to k - 1 updates late, which can change the search path.
    defer_constraint_witness : bool, default=False
        True skips the constraint callbacks during the search and calls them once at the
        returned vertex. The same ``max_evaluations`` then evaluates about
        ``1 + callback_count`` times as many designs. It requires an ``evaluation`` that gives
        every constraint term zero weight, so that the search path does not change. If the
        budget denies the final call, ``final_constraints`` and ``feasible`` are None.
        Tradeoff: the witness is then a new observation, so a noisy or stateful constraint
        callback can give another verdict.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization and constraint merit terms.
    stop_callback : StopCallback | None, default=None
        Called after each update. A True return stops the run with STOPPED.
    retain_evaluations : bool, default=False
        True keeps the objective decomposition of every evaluated design: in each update record
        and, for the initial simplex, in the result. It changes no design, count, or status.
        With a deferred witness, these records hold ``constraints=None``.
        Tradeoff: more memory and more merit-policy work.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain.
    """

    max_iterations: int = 500
    max_evaluations: int = 10_000
    initial_step: float = 0.05
    point_tolerance: float = 1e-7
    objective_tolerance: float = 1e-10
    reflection: float = 1.0
    expansion: float = 2.0
    contraction: float = 0.5
    shrink: float = 0.5
    history_stride: int = 1
    history_limit: int | None = None
    rank_check_interval: int = 1
    defer_constraint_witness: bool = False
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    stop_callback: StopCallback | None = None
    retain_evaluations: bool = False

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        validate_integer(self.rank_check_interval, "rank_check_interval", minimum=1)
        if not isinstance(self.defer_constraint_witness, bool):
            raise TypeError("defer_constraint_witness must be a bool.")
        if not isinstance(self.retain_evaluations, bool):
            raise TypeError("retain_evaluations must be a boolean.")
        for name in ("point_tolerance", "objective_tolerance"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if not 0.0 < self.initial_step <= 1.0:
            raise ValueError("initial_step must lie in (0, 1].")
        if not np.isfinite(self.reflection) or self.reflection <= 0.0:
            raise ValueError("reflection must be finite and positive.")
        if not np.isfinite(self.expansion) or self.expansion <= max(1.0, self.reflection):
            raise ValueError("expansion must exceed one and reflection.")
        for name in ("contraction", "shrink"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} must lie in (0, 1).")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        # A deferred witness is valid only when the merit does not read the residuals: no
        # penalty or barrier term, and zero multipliers and merit weights.
        if self.defer_constraint_witness and (
            self.evaluation.penalty_constant > 0.0
            or any(
                np.any(np.asarray(getattr(self.evaluation, name)) != 0.0)
                for name in (
                    "inequality_lagrange",
                    "equality_lagrange",
                    "inequality_merit_weight",
                    "equality_merit_weight",
                )
            )
        ):
            raise ValueError(
                "defer_constraint_witness requires an evaluation policy that gives every "
                "constraint term zero weight."
            )
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class NelderMeadIteration(IterationRecord):
    """One completed simplex update. All arrays are read-only and in physical coordinates.

    Attributes
    ----------
    starting_simplex, simplex : FloatArray
        Vertices before and after the update, one per row.
    simplex_objectives : FloatArray
        Merit of each row of ``simplex``.
    trial_points, trial_objectives : FloatArray
        Every design evaluated in this update, rejected trials included, and their merits.
    operation : str
        ``"reflection"``, ``"expansion"``, ``"outside_contraction"``, ``"inside_contraction"``,
        ``"shrink"``, ``"partial_shrink"`` (the budget stopped a shrink), or ``"rebuild"``.
    simplex_diameter : float
        Largest normalized distance from the best vertex after the update.
    trial_evaluations : tuple[ObjectiveEvaluation, ...] | None
        One objective decomposition per row of ``trial_points`` with
        ``NelderMeadOptions.retain_evaluations``; otherwise None. The inherited ``evaluation``
        then holds the decomposition of ``point``, the best vertex.
    """

    starting_simplex: FloatArray
    simplex: FloatArray
    simplex_objectives: FloatArray
    trial_points: FloatArray
    trial_objectives: FloatArray
    operation: str
    simplex_diameter: float
    trial_evaluations: tuple[ObjectiveEvaluation, ...] | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class NelderMeadResult(ConstrainedOptimizationResult):
    """Result of :func:`nelder_mead`, with the optional records of the initial simplex.

    The three fields below are None unless ``NelderMeadOptions.retain_evaluations`` is True.
    They keep construction order: row 0 is the start vertex and row k + 1 steps the k-th free
    coordinate. The update records show the simplex only after the first update sorts it,
    so these fields are the only place that ties each initial vertex to the coordinate it
    probes. Zero rows mean that the budget admitted no complete initial design.

    Attributes
    ----------
    initial_simplex : FloatArray | None
        Evaluated initial vertices, shape (n_vertices, n_variables): the designs that the
        callbacks received.
    initial_simplex_objectives : FloatArray | None
        Merit of each initial vertex, shape (n_vertices,).
    initial_simplex_evaluations : tuple[ObjectiveEvaluation, ...] | None
        Objective decomposition of each initial vertex, from the same callback batch.
    """

    initial_simplex: FloatArray | None = None
    initial_simplex_objectives: FloatArray | None = None
    initial_simplex_evaluations: tuple[ObjectiveEvaluation, ...] | None = None


def nelder_mead(
    problem: OptimizationProblem, *, options: NelderMeadOptions | None = None
) -> NelderMeadResult:
    """Minimize a scalar objective with the bounded Nelder-Mead simplex.

    The module docstring explains the method and its limits.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous starting design in a box with finite bounds. Constraints are optional
        and act only through the merit terms of ``options.evaluation``.
    options : NelderMeadOptions | None
        None uses ``NelderMeadOptions()``.

    Returns
    -------
    NelderMeadResult
        The best evaluated vertex, its constraint witness in ``final_constraints``, the counts,
        and the update records. :class:`~designoptpy.point.OptimizationStatus` defines each
        status. A budget stop also returns the best evaluated vertex. If no complete design fits
        the budget, the result holds the initial design with NaN objective values.

    Raises
    ------
    ValueError
        The problem has integer variables, more than one initial design, or a nonfinite bound.
    """
    options = NelderMeadOptions() if options is None else options
    capped = with_row_cap(problem, options.max_evaluations)
    result = _bounded_nelder_mead(capped, options=options)
    # Return the caller's problem, as the accounting boundary does for its own copy.
    return replace(result, problem=problem) if result.problem is capped else result


def _nelder_mead_step(
    simplex: FloatArray,
    values: FloatArray,
    witnesses: list[ConstraintValues],
    vertex_records: list[ObjectiveEvaluation | None],
    evaluate_trial: Callable[
        [FloatArray], tuple[FloatArray, float, ConstraintValues, ObjectiveEvaluation | None]
    ],
    remaining_designs: Callable[[], int],
    options: NelderMeadOptions,
) -> str:
    """Update an ordered simplex in place and return the operation name.

    The caller supplies vertices in increasing merit order and room for one trial.
    Each accepted vertex keeps its observation, even if a later trial exceeds the budget.
    """
    dimension = simplex.shape[1]
    centroid = np.mean(simplex[:-1], axis=0)
    reflected, reflected_value, reflected_witness, reflected_record = evaluate_trial(
        centroid + options.reflection * (centroid - simplex[-1])
    )
    operation = "reflection"
    remaining = remaining_designs()
    if reflected_value < values[0] and remaining:
        # Keep the reflection before the expansion trial. It beats the best
        # vertex, so a problem budget that denies the expansion still returns it.
        simplex[-1], values[-1] = reflected, reflected_value
        witnesses[-1], vertex_records[-1] = reflected_witness, reflected_record
        expanded, expanded_value, expanded_witness, expanded_record = evaluate_trial(
            centroid + options.expansion * (reflected - centroid)
        )
        if expanded_value < reflected_value:
            simplex[-1], values[-1] = expanded, expanded_value
            witnesses[-1], vertex_records[-1] = expanded_witness, expanded_record
            operation = "expansion"
    elif reflected_value < values[-2] or remaining == 0:
        if reflected_value < values[-1]:
            simplex[-1], values[-1] = reflected, reflected_value
            witnesses[-1], vertex_records[-1] = reflected_witness, reflected_record
    else:
        outside = reflected_value < values[-1]
        anchor = reflected if outside else simplex[-1]
        contracted, contracted_value, contracted_witness, contracted_record = evaluate_trial(
            centroid + options.contraction * (anchor - centroid)
        )
        threshold = reflected_value if outside else values[-1]
        contraction_accepted = (
            contracted_value <= threshold if outside else contracted_value < threshold
        )
        if contraction_accepted:
            simplex[-1], values[-1] = contracted, contracted_value
            witnesses[-1], vertex_records[-1] = (
                contracted_witness,
                contracted_record,
            )
            operation = "outside_contraction" if outside else "inside_contraction"
        else:
            operation = "shrink"
            for vertex in range(1, dimension + 1):
                if remaining_designs() < 1:
                    operation = "partial_shrink"
                    break
                (
                    simplex[vertex],
                    values[vertex],
                    witnesses[vertex],
                    vertex_records[vertex],
                ) = evaluate_trial(simplex[0] + options.shrink * (simplex[vertex] - simplex[0]))
    return operation


@account_evaluations
def _bounded_nelder_mead(
    problem: OptimizationProblem, *, options: NelderMeadOptions
) -> NelderMeadResult:
    """Run the bounded Nelder-Mead search inside the accounting boundary.

    :func:`nelder_mead` documents the method. This function holds its steps; the accounting
    boundary counts its callback rows and qualifies its returned vertex.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose ``evaluation_budget`` already includes ``options.max_evaluations``.
    options : NelderMeadOptions
        Simplex controls.

    Returns
    -------
    NelderMeadResult
        Result described by :func:`nelder_mead`.
    """
    problem.require_continuous("nelder_mead")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("nelder_mead requires exactly one initial design.")
    lower, width = problem.bounds.lower, problem.bounds.width
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(width)):
        raise ValueError("nelder_mead requires finite bounds and widths.")
    free = np.flatnonzero(width > 0.0)
    dimension = len(free)
    initial_point = problem.initial_design[0].copy()
    callback_count = 0 if problem.constraints is None else problem.constraints.callback_count
    if options.defer_constraint_witness:
        # The options require zero weight for every constraint term, so the merit equals the
        # scalarized objective and an evaluator without constraint sources gives the same
        # values. A design then costs one objective row. The rows of the final constraint call
        # at the returned vertex stay reserved.
        evaluator = ObjectiveEvaluator(
            replace(problem, constraints=None, linear_constraints=None), options.evaluation
        )
        rows_per_design, reserved_rows = 1, callback_count
    else:
        # One design sends one objective row and one row to each nonlinear constraint callback.
        evaluator = ObjectiveEvaluator(problem, options.evaluation)
        rows_per_design, reserved_rows = 1 + callback_count, 0

    def remaining_designs() -> int:
        """Return how many more designs fit in ``max_evaluations``, at least zero."""
        used = evaluator.objective_evaluations + evaluator.constraint_evaluations
        return max(0, (options.max_evaluations - reserved_rows - used) // rows_per_design)

    normalized = (initial_point[free] - lower[free]) / width[free]
    simplex = np.tile(normalized, (dimension + 1, 1))
    for coordinate in range(dimension):
        direction = 1.0 if normalized[coordinate] <= 0.5 else -1.0
        step = min(options.initial_step, max(normalized[coordinate], 1 - normalized[coordinate]))
        simplex[coordinate + 1, coordinate] += direction * step
    # Evaluate as many initial vertices as the row cap permits, in one batch.
    evaluated_count = min(dimension + 1, remaining_designs())
    simplex = simplex[:evaluated_count]
    physical = np.tile(initial_point, (evaluated_count, 1))
    physical[:, free] = lower[free] + simplex * width[free]
    retain = options.retain_evaluations

    def evaluate_designs(
        designs: FloatArray,
    ) -> tuple[FloatArray, ConstraintValues, list[ObjectiveEvaluation | None]]:
        """Evaluate design rows and return their merits, constraint values, and records.

        With ``retain_evaluations`` the same callback batch also gives one decomposition record
        per row. Under a deferred witness the evaluator has no constraint source, so a record
        would state zero-column constraint values, that is, a problem without constraints. Such
        a record holds ``constraints=None`` instead.

        Parameters
        ----------
        designs : FloatArray
            Physical design rows, shape (n_rows, n_variables).

        Returns
        -------
        tuple[FloatArray, ConstraintValues, list[ObjectiveEvaluation | None]]
            Merits, shape (n_rows,), the constraint values of the same batch, and one record per
            row (all None without ``retain_evaluations``).
        """
        if not retain:
            merits, constraints = evaluator.values_and_constraints(designs)
            return merits, constraints, [None] * merits.shape[0]
        merits, constraints, record = evaluator.values_constraints_and_records(designs)
        records: list[ObjectiveEvaluation | None] = [
            replace(record(row), constraints=None)
            if options.defer_constraint_witness
            else record(row)
            for row in range(merits.shape[0])
        ]
        return merits, constraints, records

    initial_values: FloatArray | None = None
    # witnesses[i] holds the constraint values observed with the accepted value of vertex i.
    # Every vertex update below moves the witness together with the vertex and its value. With
    # a deferred witness the evaluator has no constraint source, so these records have zero
    # columns, and the final call after the search gives the witness of the returned vertex.
    # vertex_records[i] moves the same way: the decomposition record of vertex i, or None.
    witnesses: list[ConstraintValues] = []
    vertex_records: list[ObjectiveEvaluation | None] = []
    unevaluated_message = "max_evaluations admits no complete design evaluation."
    if evaluated_count:
        try:
            initial_values, initial_constraints, vertex_records = evaluate_designs(physical)
            witnesses = [initial_constraints.row(vertex) for vertex in range(evaluated_count)]
        except EvaluationBudgetExceededError as error:
            unevaluated_message = (
                f"Evaluation budget denied the initial {error.callback_kind} batch."
            )
    if initial_values is None:
        # No design has a value: the row cap admits none, or the problem budget denied them.
        # Retained initial-simplex fields then have zero rows: nothing was observed.
        return NelderMeadResult(
            problem=problem,
            point=initial_point,
            objective_value=float("nan"),
            status=OptimizationStatus.MAX_EVALUATIONS,
            success=False,
            message=unevaluated_message,
            n_iterations=0,
            counts=EvaluationCounts(
                objective=evaluator.objective_evaluations,
                constraints=evaluator.constraint_evaluations,
            ),
            initial_point=initial_point,
            initial_objective_value=float("nan"),
            final_constraints=None,
            initial_simplex=np.empty((0, initial_point.size)) if retain else None,
            initial_simplex_objectives=np.empty(0) if retain else None,
            initial_simplex_evaluations=() if retain else None,
        )
    # The initial simplex in construction order, before the first update sorts it.
    initial_simplex = physical.copy() if retain else None
    initial_simplex_objectives = initial_values.copy() if retain else None
    initial_simplex_evaluations = (
        tuple(record for record in vertex_records if record is not None) if retain else None
    )
    values = initial_values
    initial_value = float(values[0])
    history: list[NelderMeadIteration] = []
    trial_points: list[FloatArray] = []
    trial_values: list[float] = []
    trial_records: list[ObjectiveEvaluation] = []

    # This nested function updates the shared trial history and evaluation counts.
    def evaluate_trial(
        candidate: FloatArray,
    ) -> tuple[FloatArray, float, ConstraintValues, ObjectiveEvaluation | None]:
        """Mirror one normalized trial into the box, evaluate it, and log it as a trial.

        The mirror map ``1 - abs(mod(u, 2) - 1)`` reflects a coordinate repeatedly at 0 and 1,
        so every finite input lands in ``[0, 1]``.

        Parameters
        ----------
        candidate : FloatArray
            Trial in normalized free coordinates, shape (n_free,); any finite values.

        Returns
        -------
        candidate : FloatArray
            Mirrored trial in ``[0, 1]``, shape (n_free,).
        objective : float
            Evaluator scalar at the corresponding physical design.
        witness : ConstraintValues
            Constraint values observed in the same callback batch, one row.
        record : ObjectiveEvaluation | None
            Decomposition record of the trial, or None without ``retain_evaluations``.
        """
        candidate = 1.0 - np.abs(np.remainder(candidate, 2.0) - 1.0)
        point = initial_point.copy()
        point[free] = lower[free] + width[free] * candidate
        # The batch has one row, so its constraint values are the witness of this trial.
        objective, witness, records = evaluate_designs(point.reshape(1, -1))
        trial_points.append(point)
        trial_values.append(float(objective[0]))
        if records[0] is not None:
            trial_records.append(records[0])
        return candidate, float(objective[0]), witness, records[0]

    completed = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    if evaluated_count < dimension + 1:
        status, message = (
            OptimizationStatus.MAX_EVALUATIONS,
            "Simplex initialization budget reached.",
        )
    elif dimension == 0:
        status, message = OptimizationStatus.CONVERGED, "All coordinates are fixed."
    else:
        # A problem evaluation_budget can deny a trial before max_evaluations is reached.
        # The denied update is incomplete; the retained vertices stay valid evaluated designs.
        previous_operation: str | None = None
        try:
            for iteration in range(1, options.max_iterations + 1):
                ordering = np.argsort(values, kind="stable")
                simplex, values = simplex[ordering], values[ordering]
                witnesses = [witnesses[index] for index in ordering]
                vertex_records = [vertex_records[index] for index in ordering]
                diameter = float(np.max(np.linalg.norm(simplex - simplex[0], axis=1)))
                if (
                    diameter <= options.point_tolerance
                    and np.ptp(values) <= options.objective_tolerance
                ):
                    status, message = (
                        OptimizationStatus.CONVERGED,
                        "Simplex spread is within tolerance.",
                    )
                    break
                if remaining_designs() < 1:
                    status, message = (
                        OptimizationStatus.MAX_EVALUATIONS,
                        "max_evaluations admits no further design.",
                    )
                    break
                starting = np.tile(initial_point, (dimension + 1, 1))
                starting[:, free] = lower[free] + simplex * width[free]
                trial_points.clear()
                trial_values.clear()
                trial_records.clear()

                # The rank test (one singular value decomposition) runs every
                # rank_check_interval updates and after every shrink or rebuild, which move
                # several vertices at once.
                check_rank = (iteration - 1) % options.rank_check_interval == 0 or (
                    previous_operation in ("shrink", "partial_shrink", "rebuild")
                )
                if check_rank and np.linalg.matrix_rank(simplex[1:] - simplex[0]) < dimension:
                    if remaining_designs() < dimension:
                        status, message = (
                            OptimizationStatus.MAX_EVALUATIONS,
                            "Rebuild budget reached.",
                        )
                        break
                    for coordinate in range(dimension):
                        candidate = simplex[0].copy()
                        direction = 1.0 if candidate[coordinate] <= 0.5 else -1.0
                        step = min(max(diameter, options.point_tolerance), 0.5)
                        candidate[coordinate] += direction * step
                        vertex = coordinate + 1
                        (
                            simplex[vertex],
                            values[vertex],
                            witnesses[vertex],
                            vertex_records[vertex],
                        ) = evaluate_trial(candidate)
                    operation = "rebuild"
                else:
                    operation = _nelder_mead_step(
                        simplex,
                        values,
                        witnesses,
                        vertex_records,
                        evaluate_trial,
                        remaining_designs,
                        options,
                    )
                previous_operation = operation
                best = int(np.argmin(values))
                physical = np.tile(initial_point, (dimension + 1, 1))
                physical[:, free] = lower[free] + simplex * width[free]
                diameter = float(np.max(np.linalg.norm(simplex - simplex[best], axis=1)))
                history.append(
                    NelderMeadIteration(
                        iteration=iteration,
                        point=physical[best],
                        objective_value=float(values[best]),
                        starting_simplex=starting,
                        simplex=physical,
                        simplex_objectives=values,
                        trial_points=np.asarray(trial_points),
                        trial_objectives=np.asarray(trial_values),
                        operation=operation,
                        simplex_diameter=diameter,
                        evaluation=vertex_records[best],
                        trial_evaluations=tuple(trial_records) if retain else None,
                    )
                )
                _retain_history(history, options.history_stride, options.history_limit)
                completed = iteration
                if options.stop_callback is not None and options.stop_callback(history[-1]):
                    status, message = OptimizationStatus.STOPPED, "Stopped by callback."
                    break
                if (
                    diameter <= options.point_tolerance
                    and np.ptp(values) <= options.objective_tolerance
                ):
                    status, message = (
                        OptimizationStatus.CONVERGED,
                        "Simplex spread is within tolerance.",
                    )
                    break
                if remaining_designs() < 1:
                    status, message = (
                        OptimizationStatus.MAX_EVALUATIONS,
                        "max_evaluations admits no further design.",
                    )
                    break
        except EvaluationBudgetExceededError as error:
            status = OptimizationStatus.MAX_EVALUATIONS
            message = f"Evaluation budget denied a {error.callback_kind} batch."
    best = int(np.argmin(values))
    point = initial_point.copy()
    point[free] = lower[free] + simplex[best] * width[free]
    # The witness of the accepted observation of the returned vertex qualifies it.
    final_constraints: ConstraintValues | None = witnesses[best]
    if options.defer_constraint_witness:
        # One constraint call at the returned vertex gives its witness. Its rows are reserved
        # in max_evaluations. A problem budget below that cap can still deny the call; then no
        # witness exists, and the accounting boundary reports the denied final check.
        try:
            final_constraints = problem.evaluate_constraints(point)
        except EvaluationBudgetExceededError:
            final_constraints = None
    return NelderMeadResult(
        problem=problem,
        point=point,
        objective_value=float(values[best]),
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
        ),
        initial_point=initial_point,
        initial_objective_value=initial_value,
        history=tuple(history),
        final_constraints=final_constraints,
        initial_simplex=initial_simplex,
        initial_simplex_objectives=initial_simplex_objectives,
        initial_simplex_evaluations=initial_simplex_evaluations,
    )
