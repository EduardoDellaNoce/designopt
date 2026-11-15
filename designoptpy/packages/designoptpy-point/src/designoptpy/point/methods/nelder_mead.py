# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Minimize a bounded scalar objective with Nelder-Mead simplex updates.

The solver accepts one continuous starting design, finite bounds, and optional linear and
nonlinear constraints. It returns the best retained vertex, actual counts, and simplex/trial
history. It normalizes free coordinates to [0, 1] and excludes fixed coordinates. It mirrors
trial coordinates repeatedly into the box.

``max_evaluations`` caps the objective rows plus the nonlinear constraint callback rows. Each
design costs ``1 + callback_count`` rows, so the solver plans every batch in whole designs:
``floor(remaining_rows / rows_per_design)``. If the initial simplex cannot fit, the solver
returns its best evaluated vertex and MAX_EVALUATIONS. A batch that the problem
``evaluation_budget`` denies also stops the run with MAX_EVALUATIONS instead of raising. A denied
initial simplex returns the initial design with a NaN objective, and a later denial keeps the
retained vertices. A reflection that beats the best vertex replaces the worst vertex before the
expansion trial, so a denied expansion still returns that reflection.

Convergence requires both a small normalized simplex diameter and a small objective spread. This
convergence check does not certify stationarity.

Constraints enter the simplex comparisons only through the merit of ``options.evaluation``: its
penalty, barrier, merit-weight, and multiplier terms. The default ``penalty_constant=0`` adds no
term, so the search itself is unconstrained. Each retained vertex keeps the constraint values
observed in the same callback batch as its accepted objective value (its constraint witness). The
result returns the witness of the best vertex in ``final_constraints``, and the accounting
boundary classifies the vertex with it. Thus the final check needs no new callback row and stays
inside ``max_evaluations``. A noisy or stateful constraint callback can give another value for a
repeated design, so the verdict never comes from another observation with equal coordinates.
A converged infeasible vertex reports INFEASIBLE. A penalty merit with an independent final verdict
is a constraint treatment for derivative-free search; it gives no feasibility guarantee.

The option ``NelderMeadOptions.defer_constraint_witness`` (default False) skips the constraint
callbacks at the vertices and trials when the merit gives every constraint term zero weight. A
design then costs one row. One constraint call at the returned vertex after the search gives
its witness, and ``max_evaluations`` keeps ``callback_count`` rows for that call. The simplex
path does not change, but the witness is then a new observation.

A simplex has d+1 vertices for d free coordinates. The solver reflects its worst vertex through
the centroid of the other vertices. It expands a good reflection, contracts an unsuccessful
reflection, and shrinks after a failed contraction. The configurable coefficients default to
(1, 2, 1/2, 1/2). This derivative-free simplex is a geometric search object, distinct from
linear-programming simplex. If mirroring causes numerical rank loss before geometric
convergence, the solver rebuilds inward coordinate vertices at the current scale. Bounds and
rebuilding change the classical unconstrained method.

Rank loss means the vertex differences no longer span all free design directions.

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

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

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
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class NelderMeadOptions(ImmutableArrayRecord):
    """Configure bounded Nelder-Mead geometry, budgets, and retained trial records.

    The defaults are 500 iterations, 10000 callback rows, and initial_step=0.05 of each free
    bound width. point_tolerance=1e-7 bounds the normalized distance from the best vertex;
    objective_tolerance=1e-10 bounds the objective spread. Both convergence checks are required.

    max_evaluations counts the objective rows plus the nonlinear constraint callback rows,
    including simplex initialization and the final feasibility check; linear constraint rows cost
    no callback row. A design costs ``1 + problem.constraints.callback_count`` rows.

    The default reflection, expansion, contraction, and shrink coefficients are 1, 2, 0.5, and
    0.5. The options require positive reflection, expansion greater than one and reflection, and
    contraction/shrink strictly between zero and one.

    history_stride retains the first, latest, and stride-aligned updates; callbacks receive every
    completed update. history_limit (None or positive) keeps only the most recent retained
    updates; counts and n_iterations still include every update. evaluation configures
    scalarization and the constraint merit terms; its default ``penalty_constant=0`` leaves the
    search unconstrained. These controls change geometric exploration and stopping without
    requiring derivatives.

    rank_check_interval (a positive integer, default 1) sets how often the solver tests the
    simplex for rank loss before an update. The test is one singular value decomposition of the
    d-by-d vertex differences, ``O(d**3)`` work for d free coordinates, while an ordinary update
    costs ``O(d**2)``. With k > 1, the test runs at the first update, every k updates, and after
    every shrink or rebuild. Tradeoff: a degenerate simplex can then be detected up to k - 1
    updates later, so the trajectory and the operation history can differ. The convergence tests
    do not use the rank, so the statuses keep their meaning. No cheaper test makes the same
    decision, so the default keeps the test at every update.

    defer_constraint_witness (default False) selects where the constraint witness of the returned
    vertex comes from. The witness is the constraint values that qualify the vertex. With False,
    every vertex and trial also runs the nonlinear constraint callbacks, and the witness is the
    constraint batch of the accepted objective value. With True, the vertices and trials run only
    the objective, and one constraint call at the returned vertex after the search gives the
    witness. A design then costs one row, and ``callback_count`` rows of ``max_evaluations`` stay
    reserved for the final call, so the same cap evaluates about ``1 + callback_count`` times as
    many designs. The option requires an ``evaluation`` policy that gives every constraint term
    zero weight (``penalty_constant=0``, zero multipliers and merit weights), because only then
    the merit, and so the simplex path, does not read the residuals.
    Tradeoffs: the witness is a new observation, not the batch of the accepted objective value,
    so a noisy or stateful constraint callback can give another verdict. A constraint callback
    error at a rejected trial no longer occurs. ``counts.constraints`` and the row-cap stop
    change. The default keeps the witness of the accepted observation.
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

    def __post_init__(self) -> None:
        """Validate simplex geometry, budgets, and callbacks before objective work.

        The method requires positive reflection and larger expansion.
        It requires contraction and shrink factors between zero and one.
        These ranges preserve the stated outward and inward simplex movements.
        It freezes the validated configuration for use throughout the search.

        No explicit inputs. The initialized fields are documented on :class:`NelderMeadOptions`.

        Returns
        -------
        None
            The method validates and initializes this NelderMeadOptions instance in place. It
            returns no value.

        Raises
        ------
        TypeError, ValueError
            A simplex control has an unsupported type or value, or ``defer_constraint_witness``
            is True with an ``evaluation`` policy that gives a constraint term a nonzero weight.
        """
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        validate_integer(self.rank_check_interval, "rank_check_interval", minimum=1)
        if not isinstance(self.defer_constraint_witness, bool):
            raise TypeError("defer_constraint_witness must be a bool.")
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
    """Record the simplex before and after one completed bounded update.

    starting_simplex and simplex use physical coordinates; simplex_objectives aligns with the
    latter. trial_points and trial_objectives separately retain evaluated proposals, including
    rejected proposals. operation identifies reflection, expansion, inside/outside contraction,
    shrink, partial_shrink, or rebuild. simplex_diameter is the largest normalized distance from the
    best vertex after the update. All arrays are read-only copies of the recorded state of the
    geometric search state.
    """

    starting_simplex: FloatArray
    simplex: FloatArray
    simplex_objectives: FloatArray
    trial_points: FloatArray
    trial_objectives: FloatArray
    operation: str
    simplex_diameter: float


def nelder_mead(
    problem: OptimizationProblem, *, options: NelderMeadOptions | None = None
) -> ConstrainedOptimizationResult:
    """Minimize a scalarized objective with a bounded, mirrored Nelder-Mead simplex.

    The function uses one continuous starting point and finite bounds, with optional linear and
    nonlinear constraints. It returns the best retained vertex, exact callback counts, and
    geometric/trial records. It mirrors proposals into normalized free coordinates and rebuilds
    a rank-deficient simplex when needed. Convergence requires both small vertex spread and
    small objective spread. These derivative-free stopping checks do not establish first-order
    stationarity.

    A geometric simplex has one more vertex than free coordinates.
    Its centroid is the mean of the selected vertices.
    Rank loss means vertex differences no longer span all free directions; rebuilding restores
    coordinate exploration.

    Constraints act on the search only through the merit terms of ``options.evaluation``; the
    default ``penalty_constant=0`` leaves the search unconstrained. Each retained vertex keeps
    the constraint values observed with its accepted objective value (its constraint witness).
    The accounting boundary classifies the returned vertex with that witness, not with another
    observation of equal coordinates. With ``options.defer_constraint_witness`` True, the
    vertices and trials call only the objective, and one constraint call at the returned vertex
    gives its witness. ``max_evaluations`` caps the objective rows plus the
    nonlinear constraint callback rows, the final feasibility check included. The solver therefore
    runs on a copy of ``problem`` whose ``evaluation_budget`` holds the smaller of
    ``max_evaluations`` and the problem budget
    (:func:`~designoptpy.point._accounting.with_row_cap`);
    the result returns the caller's ``problem``.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous starting point in a finite box, with optional ``constraints`` and
        ``linear_constraints``.
    options : NelderMeadOptions | None
        Simplex controls; omitted values use the documented defaults.

    Returns
    -------
    ConstrainedOptimizationResult
        Best evaluated design, exact evaluation counts, and simplex trace.
        ``final_constraints`` holds the constraint witness of the returned vertex, one row
        (zero columns without constraints). With a deferred witness whose final constraint call
        the problem ``evaluation_budget`` denies, it is None, and the accounting boundary reports
        MAX_EVALUATIONS with ``feasible=None``.
        An incomplete initialization returns its best evaluated vertex with
        MAX_EVALUATIONS and zero completed iterations. When ``max_evaluations``
        admits no complete design, or the problem ``evaluation_budget`` denies the
        initial simplex, the result holds the initial design, NaN objective values,
        ``final_constraints=None``, and MAX_EVALUATIONS. A later denial returns the best
        retained vertex with MAX_EVALUATIONS and the completed updates; the denied update is
        not recorded. A denied expansion keeps its evaluated reflection, which beat
        the best vertex. ``feasible`` is the final verdict of the accounting boundary;
        a converged infeasible vertex reports INFEASIBLE.
    """
    options = NelderMeadOptions() if options is None else options
    capped = with_row_cap(problem, options.max_evaluations)
    result = _bounded_nelder_mead(capped, options=options)
    # Return the caller's problem, as the accounting boundary does for its own copy.
    return replace(result, problem=problem) if result.problem is capped else result


@account_evaluations
def _bounded_nelder_mead(
    problem: OptimizationProblem, *, options: NelderMeadOptions
) -> ConstrainedOptimizationResult:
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
    ConstrainedOptimizationResult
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
        """Return how many more designs fit in ``max_evaluations``.

        No explicit inputs. It reads the enclosing evaluation counters, total row limit, rows
        required per design, and rows reserved for a deferred final constraint call.

        Returns
        -------
        int
            ``floor((max_evaluations - reserved_rows - used_rows) / rows_per_design)``, at least
            zero, with the objective and constraint rows used so far.
        """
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
    initial_values: FloatArray | None = None
    # witnesses[i] holds the constraint values observed with the accepted value of vertex i.
    # Every vertex update below moves the witness together with the vertex and its value. With
    # a deferred witness the evaluator has no constraint source, so these records have zero
    # columns, and the final call after the search gives the witness of the returned vertex.
    witnesses: list[ConstraintValues] = []
    unevaluated_message = "max_evaluations admits no complete design evaluation."
    if evaluated_count:
        try:
            initial_values, initial_constraints = evaluator.values_and_constraints(physical)
            witnesses = [initial_constraints.row(vertex) for vertex in range(evaluated_count)]
        except EvaluationBudgetExceededError as error:
            unevaluated_message = (
                f"Evaluation budget denied the initial {error.callback_kind} batch."
            )
    if initial_values is None:
        # No design has a value: the row cap admits none, or the problem budget denied them.
        return ConstrainedOptimizationResult(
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
        )
    values = initial_values
    initial_value = float(values[0])
    history: list[NelderMeadIteration] = []
    trial_points: list[FloatArray] = []
    trial_values: list[float] = []

    # This nested function updates the shared trial history and evaluation counts.
    def evaluate_trial(candidate: FloatArray) -> tuple[FloatArray, float, ConstraintValues]:
        """Mirror one normalized trial into the box and evaluate its physical design.

        The function returns the repaired free-coordinate vector, scalar objective, and
        constraint witness. It appends the physical design and value to the shared current-trial
        logs.
        Mirroring preserves finite-box queries while changing the unconstrained trial
        geometry.

        The mirror map is ``1 - abs(mod(u, 2) - 1)``. It reflects a coordinate repeatedly at
        0 and 1, so every finite input maps into ``[0, 1]``.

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
        """
        candidate = 1.0 - np.abs(np.remainder(candidate, 2.0) - 1.0)
        point = initial_point.copy()
        point[free] = lower[free] + width[free] * candidate
        # The batch has one row, so its constraint values are the witness of this trial.
        objective, witness = evaluator.values_and_constraints(point)
        trial_points.append(point)
        trial_values.append(float(objective[0]))
        return candidate, float(objective[0]), witness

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
                        simplex[vertex], values[vertex], witnesses[vertex] = evaluate_trial(
                            candidate
                        )
                    operation = "rebuild"
                else:
                    centroid = np.mean(simplex[:-1], axis=0)
                    reflected, reflected_value, reflected_witness = evaluate_trial(
                        centroid + options.reflection * (centroid - simplex[-1])
                    )
                    operation = "reflection"
                    remaining = remaining_designs()
                    if reflected_value < values[0] and remaining:
                        # Keep the reflection before the expansion trial. It beats the best
                        # vertex, so a problem budget that denies the expansion still returns it.
                        simplex[-1], values[-1] = reflected, reflected_value
                        witnesses[-1] = reflected_witness
                        expanded, expanded_value, expanded_witness = evaluate_trial(
                            centroid + options.expansion * (reflected - centroid)
                        )
                        if expanded_value < reflected_value:
                            simplex[-1], values[-1] = expanded, expanded_value
                            witnesses[-1] = expanded_witness
                            operation = "expansion"
                    elif reflected_value < values[-2] or remaining == 0:
                        if reflected_value < values[-1]:
                            simplex[-1], values[-1] = reflected, reflected_value
                            witnesses[-1] = reflected_witness
                    else:
                        outside = reflected_value < values[-1]
                        anchor = reflected if outside else simplex[-1]
                        contracted, contracted_value, contracted_witness = evaluate_trial(
                            centroid + options.contraction * (anchor - centroid)
                        )
                        threshold = reflected_value if outside else values[-1]
                        contraction_accepted = (
                            contracted_value <= threshold
                            if outside
                            else contracted_value < threshold
                        )
                        if contraction_accepted:
                            simplex[-1], values[-1] = contracted, contracted_value
                            witnesses[-1] = contracted_witness
                            operation = "outside_contraction" if outside else "inside_contraction"
                        else:
                            operation = "shrink"
                            for vertex in range(1, dimension + 1):
                                if remaining_designs() < 1:
                                    operation = "partial_shrink"
                                    break
                                simplex[vertex], values[vertex], witnesses[vertex] = evaluate_trial(
                                    simplex[0] + options.shrink * (simplex[vertex] - simplex[0])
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
    return ConstrainedOptimizationResult(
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
    )
