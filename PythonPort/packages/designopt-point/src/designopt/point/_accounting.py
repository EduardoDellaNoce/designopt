"""Scoped accounting at user callback boundaries, including nested solver work.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import wraps
from typing import Concatenate, cast

from designopt.point.methods.pareto_search import MultiobjectiveOptimizationResult
from designopt.point.problem import (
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
            objective=wrap(problem.objective, "objective"),
            constraints=constraints(problem.constraints),
        )
        result = solver(instrumented, *args, **kwargs)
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
