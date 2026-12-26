# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Successive halving and Hyperband for a multi-fidelity objective.

A bracket starts with independent uniform draws from the finite design box.
Each rung evaluates its designs at one resource. Of n designs, the best
floor(n / eta) advance to the next rung at eta times the resource.
Ties keep input order. Each promotion costs the full new resource.
This procedure follows Karnin, Koren and Somekh (2013) and Jamieson and
Talwalkar (2016). It works best when cheap evaluations predict the final
ranking. A poor prediction can eliminate the best design.

Hyperband (Li et al., 2017) varies the balance between the number of draws
and their initial resource. With maximum resource R and minimum m, the
deepest bracket has s_max = floor(log_eta(R / m)) promotions. For each
s from s_max down to zero, Hyperband starts ceil((s_max + 1) eta**s / (s + 1))
designs at R / eta**s. Before rounding, each bracket spends (s_max + 1) R.
The last bracket evaluates fresh draws directly at R. A finite schedule
cannot certify convergence or global optimality.

Examples
--------
>>> from designoptpy.point import Bounds, MultiFidelityProblem
>>> problem = MultiFidelityProblem(
...     lambda x, r: (x[:, 0] - 1 / r)**2,
...     Bounds([0.], [1.]), min_resource=1, max_resource=9,
... )
>>> result = successive_halving(problem, options=SuccessiveHalvingOptions(brackets="single", rng=7))
>>> [(len(stage.designs), stage.resource) for stage in result.rungs]
[(9, 1.0), (3, 3.0), (1, 9.0)]
>>> result.counts.objective, result.counts.resource
(13, 27.0)
"""

from __future__ import annotations

import copy
import math
import sys
from collections.abc import Iterator
from dataclasses import dataclass, replace
from fractions import Fraction
from time import perf_counter
from typing import Literal

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.multi_fidelity import (
    MultiFidelityCounts,
    MultiFidelityProblem,
    _MultiFidelityEvaluator,
)
from designoptpy.point.options import _validate_rng
from designoptpy.point.problem import OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class SuccessiveHalvingOptions(ImmutableArrayRecord):
    """Bracket selection, work limits and diagnostics for :func:`successive_halving`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    brackets : {"single", "hyperband"}, default="hyperband"
        Run the deepest bracket alone or all Hyperband brackets.
        A single bracket spends less but relies more on early rankings.
    reduction_factor : int, default=3
        Resource multiplier eta, at least 2. A larger multiplier eliminates more designs.
    n_designs : int | None, default=None
        Initial sample size for "single", at least 1. None uses eta**s_max.
        A smaller sample shortens the bracket to keep at least one design at full resource.
        Hyperband sets its own sample sizes and requires None.
    max_iterations : int | None, default=None
        Nonnegative cap on completed rungs across brackets. None allows all rungs.
    max_evaluations : int | None, default=100000
        Nonnegative row cap in addition to the problem budgets. None adds no cap.
    rng : Generator | int | None, default=None
        NumPy random generator, nonnegative seed or None for fresh entropy.
    history_stride : int, default=1
        Positive spacing of retained history records. Keep the first and latest as well.
    history_limit : int | None, default=None
        Maximum number of recent history records, at least 1. None removes this limit.
    stop_callback : StopCallback | None, default=None
        Receives each completed rung. True ends the search.

    Raises
    ------
    TypeError, ValueError
        An option has the wrong type or violates a domain or combination above.
    """

    brackets: Literal["single", "hyperband"] = "hyperband"
    reduction_factor: int = 3
    n_designs: int | None = None
    max_iterations: int | None = None
    max_evaluations: int | None = 100_000
    rng: Generator | int | None = None
    history_stride: int = 1
    history_limit: int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check the schedule and limits before drawing a sample."""
        _normalize_real_fields(self)
        validate_integer(self.reduction_factor, "reduction_factor", minimum=2)
        if self.n_designs is not None:
            validate_integer(self.n_designs, "n_designs", minimum=1)
        if self.max_iterations is not None:
            validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.max_evaluations is not None:
            validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        brackets = parse_choice(self.brackets, ("single", "hyperband"), name="brackets")
        object.__setattr__(self, "brackets", brackets)
        if brackets == "hyperband" and self.n_designs is not None:
            raise ValueError("n_designs must be None for Hyperband.")
        _validate_rng(self.rng)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SuccessiveHalvingIteration(IterationRecord):
    """Observations at one resource in one bracket.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    iteration : int
        One-based rung number across brackets, including a partial final rung.
    bracket : int
        Number s of planned promotions in this bracket.
    rung : int
        Index within the bracket, from 0 to s.
    resource : float
        Resource charged per row.
    planned_size : int
        Requested row count. A partial rung has fewer observations.
    designs : FloatArray
        Evaluated rows in callback order, shape (n, d).
    values : FloatArray
        Objective values in the same order, shape (n,).
    point, objective_value : FloatArray, float
        Best design and its value on this rung alone.
    counts : MultiFidelityCounts
        Cumulative work through these observations.
    """

    bracket: int
    rung: int
    resource: float
    planned_size: int
    designs: FloatArray
    values: FloatArray
    counts: MultiFidelityCounts


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SuccessiveHalvingResult(OptimizationResult):
    """Best design at the highest observed resource and the full record of observations.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    multi_fidelity_problem : MultiFidelityProblem
        Original problem. The inherited scalar problem uses the maximum resource.
    point : FloatArray
        Best observed design at the maximum resource. Before reaching it, the best
        design at the highest resource used so far. The box midpoint if no rows ran.
    objective_value : float
        Value at the maximum resource, or NaN until a row reaches that resource.
    initial_point, initial_objective_value : FloatArray, float
        Best design on the first rung, or the box midpoint if no rows ran.
        The value is NaN unless the first rung used the maximum resource.
    rungs : tuple[SuccessiveHalvingIteration, ...]
        All nonempty rungs, including a partial last rung when a budget cut it short.
    history : tuple[SuccessiveHalvingIteration, ...]
        Completed rungs after history thinning. Only completed rungs count in n_iterations.
    counts : MultiFidelityCounts
        Total work, including any partial rung.
    status : OptimizationStatus
        EVALUATIONS_COMPLETED means the schedule finished below all limits.
        A row or resource limit gives MAX_EVALUATIONS, including an exact tie.
        This takes precedence over MAX_ITERATIONS at the rung limit.
        A callback request takes priority over both and gives STOPPED.
        No status reports success.
    """

    multi_fidelity_problem: MultiFidelityProblem
    rungs: tuple[SuccessiveHalvingIteration, ...]
    history: tuple[SuccessiveHalvingIteration, ...] = ()
    counts: MultiFidelityCounts


@dataclass(frozen=True, slots=True)
class _FullObjective:
    """Evaluate the target for later inspection outside the solver budgets."""

    problem: MultiFidelityProblem

    def __call__(self, points: FloatArray) -> FloatArray:
        return _MultiFidelityEvaluator(self.problem).objective(points, self.problem.max_resource)


def _schedule(
    problem: MultiFidelityProblem, options: SuccessiveHalvingOptions
) -> Iterator[tuple[int, int, int, float]]:
    """Yield bracket, rung, row count and resource without materializing the plan."""
    eta = options.reduction_factor
    maximum = Fraction(problem.max_resource)
    # Exact division avoids overflow and logarithm roundoff at powers of eta.
    ratio = maximum // Fraction(problem.min_resource)
    if options.n_designs is not None:
        ratio = min(ratio, options.n_designs)
    depth = 0
    while ratio >= eta:
        ratio //= eta
        depth += 1

    for s in range(depth, -1, -1):
        scale = eta**s
        size = options.n_designs or ((depth + 1) * scale + s) // (s + 1)
        for i in range(s + 1):
            yield s, i, size, float(maximum / scale)
            size //= eta
            scale //= eta
        if options.brackets == "single":
            break


def successive_halving(
    problem: MultiFidelityProblem, *, options: SuccessiveHalvingOptions | None = None
) -> SuccessiveHalvingResult:
    """Minimize a multi-fidelity objective by promoting promising designs.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : MultiFidelityProblem
        Each callback receives the affordable prefix of one rung.
        Promoted designs incur the full resource charge again.
    options : SuccessiveHalvingOptions | None, default=None
        None uses :class:`SuccessiveHalvingOptions` defaults.

    Returns
    -------
    SuccessiveHalvingResult
        Selected design, target value when available, rungs and work counts.

    Raises
    ------
    TypeError, ValueError
        Invalid inputs, invalid objective rows or a batch too large for array indexing.
    """
    started = perf_counter()
    options = SuccessiveHalvingOptions() if options is None else options
    if not isinstance(problem, MultiFidelityProblem):
        raise TypeError("problem must be MultiFidelityProblem.")
    if not isinstance(options, SuccessiveHalvingOptions):
        raise TypeError("options must be SuccessiveHalvingOptions.")
    evaluator = _MultiFidelityEvaluator(problem, options.max_evaluations)
    bounds = problem.bounds
    generator = np.random.default_rng(options.rng)
    initial_rng_state = None
    rungs: list[SuccessiveHalvingIteration] = []
    history: list[SuccessiveHalvingIteration] = []
    completed = 0
    stopped = False
    interrupted = False
    for bracket, rung, planned, resource in _schedule(problem, options):
        if completed == options.max_iterations:
            break
        size = evaluator.affordable_rows(planned, resource)
        interrupted = size < planned
        if not size:
            break
        if rung == 0:
            if size * bounds.dimension * np.dtype(float).itemsize > sys.maxsize:
                raise ValueError("The rung exceeds array indexing limits. Set max_evaluations.")
            if not rungs:
                initial_rng_state = copy.deepcopy(generator.bit_generator.state)
            # Interpolate endpoints directly. The width of a finite box can overflow.
            weights = generator.random((size, bounds.dimension))
            with np.errstate(over="ignore", under="ignore"):
                designs = np.clip(
                    (1 - weights) * bounds.lower + weights * bounds.upper,
                    bounds.lower,
                    bounds.upper,
                )
        else:
            previous = rungs[-1]
            promoted = np.argsort(previous.values, kind="stable")[:size]
            designs = previous.designs[promoted]
        values = evaluator.objective(designs, resource)
        best = int(np.argmin(values))
        record = SuccessiveHalvingIteration(
            iteration=completed + 1,
            bracket=bracket,
            rung=rung,
            resource=resource,
            planned_size=planned,
            designs=designs,
            values=values,
            point=designs[best],
            objective_value=float(values[best]),
            counts=evaluator.counts(),
        )
        rungs.append(record)
        if interrupted:
            break
        completed += 1
        history.append(record)
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            stopped = True
            break

    if stopped:
        status = OptimizationStatus.STOPPED
        message = "The callback stopped the search."
    elif evaluator.rows == evaluator.limit:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = "The search reached the objective row limit."
    elif interrupted or evaluator.spent == problem.resource_budget:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = "The resource budget ended the search."
    elif completed == options.max_iterations:
        status = OptimizationStatus.MAX_ITERATIONS
        message = "The search reached the rung limit."
    else:
        status = OptimizationStatus.EVALUATIONS_COMPLETED
        message = "The bracket schedule finished."

    initial_value = value = math.nan
    if rungs:
        initial = rungs[0].point
        if rungs[0].resource == problem.max_resource:
            initial_value = rungs[0].objective_value
        highest = max(stage.resource for stage in rungs)
        winner = min(
            (stage for stage in rungs if stage.resource == highest),
            key=lambda stage: stage.objective_value,
        )
        point = winner.point
        if highest == problem.max_resource:
            value = winner.objective_value
    else:
        with np.errstate(under="ignore"):
            initial = point = np.clip(
                bounds.lower / 2 + bounds.upper / 2, bounds.lower, bounds.upper
            )
    target = _FullObjective(replace(problem, evaluation_budget=None, resource_budget=None))
    return SuccessiveHalvingResult(
        problem=OptimizationProblem(target, initial, bounds),
        multi_fidelity_problem=problem,
        initial_point=initial,
        initial_objective_value=initial_value,
        point=point,
        objective_value=value,
        status=status,
        success=False,
        message=message,
        n_iterations=completed,
        counts=evaluator.counts(),
        rungs=tuple(rungs),
        history=tuple(history),
        elapsed_seconds=perf_counter() - started,
        initial_rng_state=initial_rng_state,
        feasible=True if rungs else None,
        constraint_violation=0.0 if rungs else None,
        evaluation_options=EvaluationOptions(),
    )
