"""Scoped accounting at user callback boundaries, including nested solver work.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import wraps
from typing import TYPE_CHECKING, Any, Concatenate, cast

if TYPE_CHECKING:
    from designopt.point.methods.pareto_search import MultiobjectiveOptimizationResult
from designopt.point.problem import (
    FloatArray,
    NonlinearConstraints,
    OptimizationProblem,
    _CombinedConstraints,
    as_points,
)
from designopt.point.results import OptimizationResult


def account_evaluations[**P, R: OptimizationResult | MultiobjectiveOptimizationResult](
    solver: Callable[Concatenate[OptimizationProblem, P], R],
) -> Callable[Concatenate[OptimizationProblem, P], R]:
    """Count actual callback batches and rows across one complete solver invocation.

    The callback wrappers preserve values and calling conventions. Nested
    solvers keep independent counters; the outer invocation includes their
    user-model work, feasibility searches, derivatives, and result selection.
    Linear coefficient arithmetic does not invoke a user model and is excluded.
    """

    @wraps(solver)
    def counted(problem: OptimizationProblem, *args: P.args, **kwargs: P.kwargs) -> R:
        rows = {"objective": 0, "constraints": 0}
        batches = {"objective": 0, "constraints": 0}

        def wrap[T](callback: Callable[..., T], kind: str) -> Callable[..., T]:
            @wraps(callback)
            def evaluate(points: object) -> T:
                rows[kind] += as_points(points).shape[0]
                batches[kind] += 1
                return callback(points)

            return evaluate

        def constraints(source: NonlinearConstraints | None) -> NonlinearConstraints | None:
            if source is None:
                return None
            combined = source.combined
            if isinstance(combined, _CombinedConstraints):
                combined = replace(combined, nonlinear=constraints(combined.nonlinear))
            elif combined is not None:
                combined = wrap(combined, "constraints")
            return replace(
                source,
                inequality=None
                if source.inequality is None
                else wrap(source.inequality, "constraints"),
                equality=None if source.equality is None else wrap(source.equality, "constraints"),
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
            from designopt.point.results import OptimizationStatus

            feasible = bool(problem.bounds.contains(result.point)[0])
            if instrumented.constraints is not None:
                feasible = feasible and bool(
                    instrumented.constraints.evaluate(result.point).feasible(
                        instrumented.constraints.tolerance
                    )[0]
                )
            controls = kwargs.get("options")
            evaluation = getattr(controls, "evaluation", EvaluationOptions())
            merit_evaluator = ObjectiveEvaluator(problem, evaluation)

            def merit(points: object) -> FloatArray:
                """Reevaluate the saved scalarization and constraint merit for plots."""
                return merit_evaluator._evaluate(points, include_records=False)[0]

            result = replace(
                result,
                feasible=feasible,
                success=result.success and feasible,
                status=OptimizationStatus.INFEASIBLE
                if result.converged and not feasible
                else result.status,
                merit_function=result.merit_function or merit,
                evaluation_options=result.evaluation_options or evaluation,
            )
            if hasattr(result, "useful_completion"):
                # Concrete result subclasses may add completion metadata beyond
                # the common dataclass fields; the runtime feature check scopes it.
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
