# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run a local solver from a design selected by another method.

The local solver receives the outer method's counted callbacks. Its own accounting
boundary measures the cost of this start. The outer boundary also charges those rows
against the shared budget. Either boundary can deny a whole batch before it runs.

The local solver checks the bounds, constraints and termination conditions of its
own problem. Local convergence gives no evidence that other starts cannot do better.

Examples
--------
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda x: (x[:, 0] - 1.0)**2,
...     initial_design=[-1.0], lower=[-2.0], upper=[2.0],
... )
>>> run = _run_local(problem, [0.0], solver="limited-memory-bfgs")
>>> run.start.tolist()
[0.0]
>>> abs(run.result.objective_value) < 1e-10
True
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter

from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.problem import OptimizationProblem, as_points
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    OptimizationResult,
)
from designoptpy.point.workflow_dispatch import (
    SolverOptions,
    _checked_options,
    describe_solver,
    solve,
)


@dataclass(frozen=True, slots=True, eq=False)
class LocalRunRecord(ImmutableArrayRecord):
    """Keep the start, result and cost of one local solve.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    start : FloatArray
        Design supplied to the local solver, shape (n_variables,).
    result : OptimizationResult
        Local result with its own status, evidence and retained history.
        The solver must have ``local=True`` in :class:`~designoptpy.point.SolverSpec`.
        If a solver raises a budget error without returning a result, MAX_EVALUATIONS
        keeps the start with NaN merit and unknown feasibility. No iteration count
        is available in this case, so ``n_iterations`` is zero.
    counts : EvaluationCounts
        Work of this run alone. The outer method already counts its callback rows.
    """

    start: FloatArray
    result: OptimizationResult
    counts: EvaluationCounts


def _validate_local_solver(solver: str, options: SolverOptions | None = None) -> str:
    """Check local solver eligibility and options before sampling any starts."""
    spec = describe_solver(solver)
    if spec.problem_family != "scalar" or not spec.local:
        raise ValueError(f"local_solver must name a local scalar solver, got {spec.name!r}.")
    if options is not None:
        _, options_type = spec.load()
        _checked_options(options, options_type)
    return spec.name


def _run_local(
    problem: OptimizationProblem,
    start: ArrayLike,
    *,
    solver: str,
    options: SolverOptions | None = None,
    caller_problem: OptimizationProblem | None = None,
) -> LocalRunRecord:
    """Solve from one start and preserve the local evidence.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with the counted callbacks of the outer method.
    start : array_like
        One design inside the bounds, shape (n_variables,) or (1, n_variables).
    solver : str
        Registered local solver name.
    options : SolverOptions | None
        Solver options. None selects the solver defaults.
    caller_problem : OptimizationProblem | None
        Same problem with the caller's callbacks, for later merit evaluations.
        Omit only when ``problem`` already has those callbacks.

    Returns
    -------
    LocalRunRecord
        Local result and cost, including the final feasibility check.

    Raises
    ------
    TypeError, ValueError
        The start, solver or options are invalid for this problem.
    """
    name = _validate_local_solver(solver)
    starts = as_points(start, dimension=problem.bounds.dimension, name="start")
    if len(starts) != 1:
        raise ValueError("A local run requires exactly one start.")
    local = replace(problem, initial_design=starts)
    started = perf_counter()
    try:
        result = solve(local, name, options=options)
    except EvaluationBudgetExceededError as error:
        # A raw incumbent in the exception lacks the solver's merit and constraint witness.
        result = OptimizationResult(
            problem=local,
            point=starts[0],
            objective_value=float("nan"),
            status=error.status,
            success=False,
            message=f"The budget denied the {error.callback_kind} batch. No local result returned.",
            n_iterations=0,
            initial_point=starts[0],
            initial_objective_value=float("nan"),
            counts=EvaluationCounts(
                objective=error.rows["objective"],
                constraints=error.rows["constraints"],
                objective_batches=error.batches["objective"],
                constraint_batches=error.batches["constraints"],
                gradient=None,
                hessian=None,
            ),
            evaluation_options=getattr(options, "evaluation", EvaluationOptions()),
            elapsed_seconds=perf_counter() - started,
        )
    if not isinstance(result, OptimizationResult):
        raise TypeError("A local solver must return an OptimizationResult.")
    if caller_problem is not None:
        restored = replace(
            result.problem,
            objective=caller_problem.objective,
            constraints=caller_problem.constraints,
        )
        result = replace(result, problem=restored)
    return LocalRunRecord(starts[0], result, result.counts)
