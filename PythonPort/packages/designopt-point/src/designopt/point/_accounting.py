"""Count objective and constraint callback rows and batches for each solver call.

Include nested solver work and enforce optional callback row limits.
Count user callback work at its call boundary; coefficient arithmetic does not invoke a user
model. A callback is a supplied callable that the solver invokes. A callable is a function or
object that supports function-call syntax.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import wraps
from typing import TYPE_CHECKING, Any, Concatenate, cast

import numpy as np

if TYPE_CHECKING:
    from designopt.point.results import MultiobjectiveOptimizationResult
from designopt.point.problem import (
    FloatArray,
    NonlinearConstraints,
    OptimizationProblem,
    _as_real_array,
    _CombinedConstraints,
    as_points,
    normalize_constraint_matrix,
)
from designopt.point.results import OptimizationResult, OptimizationStatus


class EvaluationBudgetExceededError(RuntimeError):
    """Report a callback batch rejected before exceeding its hard row cap.

    Retain completed counts and the best captured feasible scalar-objective candidate when a new
    batch exceeds its limit.
    Reserve an entire batch before invoking the callback, so rejected rows do not contribute model
    work.

    The evaluation budget is a maximum number of design rows sent to each callback kind.
    An incumbent is the best feasible design captured so far.

    Attributes
    ----------
    channel : str
        Callback kind, ``objective`` or ``constraints``, whose next batch exceeded its row limit.
    requested_rows : int
        Number of rows in the rejected batch; none of these rows were invoked.
    rows, batches : dict[str, int]
        Actual boundary work already invoked by this accounted solver call.
    status : OptimizationStatus
        Always MAX_EVALUATIONS, a run termination rather than invalid callback data.
    incumbent_point : FloatArray | None
        Best captured feasible scalar-objective point, or None when unavailable.
    incumbent_objective : float | None
        Raw objective at that point, before any solver merit transformation.
    """

    def __init__(
        self,
        channel: str,
        requested_rows: int,
        rows: dict[str, int],
        batches: dict[str, int],
        incumbent: tuple[FloatArray, float] | None = None,
    ) -> None:
        """Capture nonconverged run evidence without invoking another model row."""
        self.channel = channel
        self.requested_rows = requested_rows
        self.rows = rows.copy()
        self.batches = batches.copy()
        self.status = OptimizationStatus.MAX_EVALUATIONS
        self.success = False
        self.incumbent_point = None if incumbent is None else incumbent[0].copy()
        self.incumbent_objective = None if incumbent is None else incumbent[1]
        super().__init__(f"evaluation_budget exceeded for {channel}.")


def account_evaluations[**P, R: OptimizationResult | MultiobjectiveOptimizationResult](
    solver: Callable[Concatenate[OptimizationProblem, P], R],
) -> Callable[Concatenate[OptimizationProblem, P], R]:
    """Count actual callback batches and rows across one complete solver invocation.

    Return a wrapped solver with separate objective and constraint counters. A function that wraps
    another function this way is a decorator.
    Count rows before each callback invocation and reject a batch that exceeds its configured row
    limit.

    The callback wrappers preserve values and calling conventions. Nested
    solvers keep independent counters; the outer invocation includes their
    user-model work, feasibility searches, derivatives, and result selection.
    Linear coefficient arithmetic does not invoke a user model and is excluded.

    Project the initial design into its bound and integer domain before invoking the solver.
    Then qualify a scalar result against its domain and configured residual acceptance rules.
    Reuse retained observation evidence when available, especially for noisy Bayesian observations.
    Otherwise, final residual qualification can make another counted constraint call.
    Qualification updates feasible and success together; converged infeasible results receive
    INFEASIBLE status. This verdict also sets ``solver_status``, because it describes the solver
    run. A converged status never comes from best-feasible selection, so the two statuses agree.
    Result subclasses also keep useful_completion consistent with verified feasibility.

    Save the effective scalarization and constraint merit for later landscape plots.
    Those later plot callbacks occur after the invocation and do not increase its completed counts.
    """

    @wraps(solver)
    def counted(problem: OptimizationProblem, *args: P.args, **kwargs: P.kwargs) -> R:
        """Run the solver and return its result with actual callback work counts.

        Keep counters and matched objective/constraint evidence local to this invocation.
        Nested solvers call these wrapped callbacks, so their model work also reaches this boundary.
        """
        rows = {"objective": 0, "constraints": 0}
        batches = {"objective": 0, "constraints": 0}
        incumbent: tuple[FloatArray, float] | None = None
        verified_evidence: tuple[FloatArray, np.ndarray[Any, np.dtype[np.bool_]]] | None = None
        last_objective: tuple[FloatArray, object] | None = None
        last_constraints: dict[str, tuple[FloatArray, object]] = {}

        def capture_incumbent() -> None:
            """Reuse matched callback evidence without spending final-check rows.

            Match the last objective design rows with recorded constraint design rows.
            Select the lowest finite feasible scalar objective without making another callback
            request.
            """
            nonlocal incumbent, verified_evidence
            if last_objective is None:
                return
            points, raw = last_objective
            try:
                values = _as_real_array(raw, name="objective")
                if values.size != points.shape[0] or values.ndim > 2:
                    return
                values = values.reshape(-1)
                if not np.all(np.isfinite(values)):
                    return
                feasible = problem.domain_contains(points)
                source = problem.constraints
                if source is not None and isinstance(source.combined, _CombinedConstraints):
                    linear = source.combined.linear.evaluate(points)
                    feasible &= linear.feasible()
                    source = source.combined.nonlinear
                if source is not None:
                    channels = (
                        ("combined",)
                        if source.combined is not None
                        else tuple(
                            name
                            for name in ("inequality", "equality")
                            if getattr(source, name) is not None
                        )
                    )
                    for channel in channels:
                        evidence = last_constraints.get(channel)
                        if evidence is None or not np.array_equal(points, evidence[0]):
                            return
                        residuals: tuple[tuple[str, object], ...]
                        if channel == "combined":
                            inequality, equality = cast(tuple[object, object], evidence[1])
                            residuals = (("inequality", inequality), ("equality", equality))
                        else:
                            residuals = ((channel, evidence[1]),)
                        for name, output in residuals:
                            residual = normalize_constraint_matrix(output, len(points), name=name)
                            feasible &= np.all(
                                (np.abs(residual) if name == "equality" else residual)
                                <= source.tolerance,
                                axis=1,
                            )
                verified_evidence = points.copy(), feasible.copy()
                indices = np.flatnonzero(feasible)
                if indices.size:
                    best = int(indices[np.argmin(values[indices])])
                    if incumbent is None or values[best] < incumbent[1]:
                        incumbent = points[best].copy(), float(values[best])
            except (TypeError, ValueError):
                # Leave callback validation errors to the consuming evaluator.
                # Evidence capture must not replace those errors.
                return

        def wrap[T](
            callback: Callable[..., T], kind: str, channel: str = "objective"
        ) -> Callable[..., T]:
            """Wrap one callback with row admission, accounting, and optional evidence capture.

            Keep the output unchanged. Share this invocation's counters and latest observations.
            Separate constraint channels must match objective rows before they certify feasibility.
            """

            @wraps(callback)
            def evaluate(points: object) -> T:
                """Reserve the complete batch, invoke the callback, and retain budget evidence.

                Reject a batch before invocation when its rows exceed the remaining limit.
                Record work at the callback boundary so rejected batches spend no model rows.
                """
                nonlocal last_objective
                sample_count = as_points(points).shape[0]
                budget = problem.evaluation_budget
                limit = None if budget is None else getattr(budget, kind)
                if limit is not None and rows[kind] + sample_count > limit:
                    raise EvaluationBudgetExceededError(
                        kind, sample_count, rows, batches, incumbent
                    )
                rows[kind] += sample_count
                batches[kind] += 1
                output = callback(points)
                if budget is not None:
                    evidence = (as_points(points).copy(), output)
                    if kind == "objective":
                        last_objective = evidence
                    else:
                        last_constraints[channel] = evidence
                    capture_incumbent()
                return output

            return evaluate

        def constraints(source: NonlinearConstraints | None) -> NonlinearConstraints | None:
            """Instrument user residual callbacks while retaining structured linear arithmetic.

            Rebuild separate or combined sources with this invocation's accounting wrappers.
            Linear matrix operations need no user callback and therefore add no callback rows.
            """
            if source is None:
                return None
            combined = source.combined
            if isinstance(combined, _CombinedConstraints):
                combined = replace(combined, nonlinear=constraints(combined.nonlinear))
            elif combined is not None:
                combined = wrap(combined, "constraints", "combined")
            return replace(
                source,
                inequality=None
                if source.inequality is None
                else wrap(source.inequality, "constraints", "inequality"),
                equality=None
                if source.equality is None
                else wrap(source.equality, "constraints", "equality"),
                combined=combined,
            )

        instrumented = replace(
            problem,
            initial_design=problem.project(problem.initial_design),
            objective=wrap(problem.objective, "objective"),
            constraints=constraints(problem.constraints),
        )
        result = solver(instrumented, *args, **kwargs)
        if isinstance(result, OptimizationResult):
            from designopt.point.evaluation import EvaluationOptions, ObjectiveEvaluator
            from designopt.point.methods.bayesian_optimization import BayesianOptimizationResult
            from designopt.point.results import OptimizationStatus

            feasible = bool(problem.domain_contains(result.point)[0])
            captured_feasibility: bool | None = None
            if isinstance(result, BayesianOptimizationResult):
                # Select objective and constraint evidence by observation row.
                # Fresh constraint-only measurements and coordinate matches can
                # refer to different noisy observations at the same design.
                captured_feasibility = bool(
                    result.selected_constraints.feasible(result.constraint_tolerance)[0]
                )
            elif problem.evaluation_budget is not None:
                if verified_evidence is not None:
                    points, flags = verified_evidence
                    matching = np.flatnonzero(np.all(points == result.point, axis=1))
                    if matching.size:
                        captured_feasibility = bool(flags[matching[0]])
                if incumbent is not None and np.array_equal(incumbent[0], result.point):
                    captured_feasibility = True
            if captured_feasibility is not None:
                feasible = feasible and captured_feasibility
            elif instrumented.constraints is not None:
                feasible = feasible and bool(
                    instrumented.constraints.evaluate(result.point).feasible()[0]
                )
            controls = kwargs.get("options")
            evaluation = getattr(controls, "evaluation", EvaluationOptions())
            merit_evaluator = ObjectiveEvaluator(problem, evaluation)

            def merit(points: object) -> FloatArray:
                """Reevaluate the saved scalarization and constraint merit for plots.

                Apply the saved evaluation policy to later plot samples.
                These plot evaluations occur after the solve and do not change completed solver
                counts.
                """
                return merit_evaluator.values(points)

            # This decorator owns the final feasibility verdict for every point method.
            # INFEASIBLE replaces only a converged status; budget and stop statuses stay.
            becomes_infeasible = result.converged and not feasible
            result = replace(
                result,
                feasible=feasible,
                success=result.success and feasible,
                status=OptimizationStatus.INFEASIBLE if becomes_infeasible else result.status,
                solver_status=OptimizationStatus.INFEASIBLE
                if becomes_infeasible
                else result.solver_status,
                message="The final design violates constraints."
                if becomes_infeasible
                else result.message,
                merit_function=result.merit_function or merit,
                evaluation_options=result.evaluation_options or evaluation,
            )
            if hasattr(result, "useful_completion"):
                # Some result subclasses add useful completion evidence.
                # Update that evidence only when the returned result exposes it.
                completion_fields: dict[str, Any] = {
                    "useful_completion": bool(result.useful_completion) and feasible
                }
                result = replace(result, **completion_fields)
        return replace(
            result,
            problem=problem if result.problem is instrumented else result.problem,
            counts=replace(
                result.counts,
                objective=rows["objective"],
                constraints=rows["constraints"],
                objective_batches=batches["objective"],
                constraint_batches=batches["constraints"],
            ),
        )

    return cast(Callable[Concatenate[OptimizationProblem, P], R], counted)
