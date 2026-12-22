# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Powell's derivative-free conjugate-direction method on a finite box.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Powell (1964, doi:10.1093/comjnl/7.2.155) minimizes along a set of directions in
turn. For a positive definite quadratic with Hessian H, directions p and q are
conjugate if pᵀHq vanishes. Moving along q then preserves a line minimum along p.
The displacement between two line minima along p is itself conjugate to p.
This property motivates trying the net displacement of a cycle as a new direction.

Each cycle starts with a basis of the free coordinates. Initially these are the
coordinate axes. Powell's replacement test compares the largest single decrease
with a quadratic prediction along the displacement. It guards against losing
independent directions. The fit needs an equally spaced third sample beyond
the cycle endpoint. If the box excludes it, the basis stays unchanged.
For inexact line minima we also check the numerical rank in units of box width.
The accepted new direction goes last, after a further search along it.

Brent's bounded search assumes a unimodal line. Noise, multiple minima and
active bounds can defeat the quadratic model. Only the box restricts the
steps. Other constraints affect the merit through the evaluation policy.
Its defaults give them zero weight. The final feasibility check uses the
constraint values of the accepted observation. A small change over a complete
cycle measures progress and does not prove stationarity.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0] + x[:, 1])**2 + (x[:, 1] - 1)**2,
...     [0, 0], [-4, -4], [4, 4])
>>> result = powell_conjugate_directions(problem)
>>> result.success and bool(np.allclose(result.point, [-1, 1], atol=1e-6))
True
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.line_search import BrentOptions, BrentSearchResult, brent_search
from designoptpy.point.problem import OptimizationProblem, _normalize_real_fields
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
class PowellConjugateDirectionsOptions(ImmutableArrayRecord):
    """Controls for :func:`powell_conjugate_directions`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    max_iterations : int, default=500
        Maximum number of cycles, at least zero.
    max_evaluations : int, default=10000
        Maximum objective and nonlinear constraint callback rows combined, at least one.
    objective_tolerance : float, default=1e-10
        Positive finite absolute tolerance on the merit change over a full cycle.
    line_search : BrentOptions, default=BrentOptions()
        Step tolerance and trace controls. One unit of step moves the most active
        coordinate by its full box width.
    history_stride : int, default=1
        Keep the first, the latest and every kth cycle, with k at least one.
    history_limit : int | None, default=None
        Keep at most this many recent records, at least one. None sets no limit.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization and constraint terms for the merit.
    stop_callback : StopCallback | None, default=None
        Receives each completed cycle, including those omitted from history.
        True requests a stop before the convergence test.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type or lies outside its domain.
    """

    max_iterations: int = 500
    max_evaluations: int = 10_000
    objective_tolerance: float = 1e-10
    line_search: BrentOptions = field(default_factory=BrentOptions)
    history_stride: int = 1
    history_limit: int | None = None
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate all controls before starting the first cycle."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not np.isfinite(self.objective_tolerance) or self.objective_tolerance <= 0.0:
            raise ValueError("objective_tolerance must be finite and positive.")
        if not isinstance(self.line_search, BrentOptions):
            raise TypeError("line_search must be BrentOptions.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class PowellConjugateDirectionsIteration(IterationRecord):
    """One completed cycle of line minimizations.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    starting_point : FloatArray
        Design before the first line search, shape (n_variables,).
    starting_objective_value : float
        Merit before the first line search.
    directions : FloatArray
        Starting basis in physical coordinates, shape (n_free, n_variables).
    line_searches : tuple[BrentSearchResult, ...]
        One search per row of ``directions``, then one along the displacement
        if the replacement test passed.
    extrapolated_objective : float | None
        Merit one more displacement beyond the sweep, or None without a probe.
    replaced_direction : int | None
        Zero-based row removed from the basis, or None if the basis stayed unchanged.
    """

    starting_point: FloatArray
    starting_objective_value: float
    directions: FloatArray
    line_searches: tuple[BrentSearchResult, ...]
    extrapolated_objective: float | None
    replaced_direction: int | None


def powell_conjugate_directions(
    problem: OptimizationProblem, *, options: PowellConjugateDirectionsOptions | None = None
) -> ConstrainedOptimizationResult:
    """Minimize a merit function by Powell's conjugate-direction method.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous problem with one starting design and finite bounds and widths.
        Callbacks receive rows of designs and return one objective or constraint row per design.
    options : PowellConjugateDirectionsOptions | None
        None uses ``PowellConjugateDirectionsOptions()``.

    Returns
    -------
    ConstrainedOptimizationResult
        Last accepted design and constraint values. CONVERGED requires a full cycle
        with absolute merit change below tolerance. This does not prove stationarity.
        An unfinished line at its iteration limit gives MAX_ITERATIONS.
        ``counts.subproblems`` counts returned line searches.

    Raises
    ------
    TypeError, ValueError
        The options, design, bounds or callback results violate their contracts.
    """
    options = PowellConjugateDirectionsOptions() if options is None else options
    if not isinstance(options, PowellConjugateDirectionsOptions):
        raise TypeError("options must be PowellConjugateDirectionsOptions.")
    capped = with_row_cap(problem, options.max_evaluations)
    result = _powell(capped, options=options)
    return replace(result, problem=problem) if result.problem is capped else result


def _powell_test(start: float, end: float, beyond: float, largest: float) -> bool:
    """Test Powell's quadratic decrease inequality after scaling its cubic terms."""
    if not beyond < start or not np.isfinite([start, end, beyond, largest]).all():
        return False
    scale = max(abs(start), abs(end), abs(beyond), largest)
    decrease = start / scale - end / scale
    extrapolated = start / scale - beyond / scale
    largest /= scale
    curvature = 2.0 * decrease - extrapolated
    return 2.0 * curvature * (decrease - largest) ** 2 < largest * extrapolated**2


def _replace_direction(
    basis: FloatArray, index: int, displacement: FloatArray, width: FloatArray
) -> FloatArray | None:
    """Scale the displacement to box units and keep only a full-rank basis."""
    free = width > 0.0
    scaled = displacement[free] / width[free]
    length = float(np.max(np.abs(scaled)))
    if length == 0.0:
        return None
    proposed = basis.copy()
    proposed[index] = basis[-1]
    proposed[-1, free] = scaled / length * width[free]
    # Test the directions that survive rounding in physical coordinates.
    normalized = proposed[:, free] / width[free]
    return proposed if np.linalg.matrix_rank(normalized) == len(basis) else None


@account_evaluations
def _powell(
    problem: OptimizationProblem, *, options: PowellConjugateDirectionsOptions
) -> ConstrainedOptimizationResult:
    """Run the bounded cycles under the shared callback budget."""
    problem.require_continuous("powell_conjugate_directions")
    if len(problem.initial_design) != 1:
        raise ValueError("powell_conjugate_directions requires exactly one initial design.")
    with np.errstate(over="ignore"):
        width = problem.bounds.width
    if not np.isfinite(width).all():
        raise ValueError("powell_conjugate_directions requires finite bounds and widths.")
    free = np.flatnonzero(width > 0.0)
    directions = np.zeros((free.size, width.size))
    directions[np.arange(free.size), free] = width[free]
    initial = problem.initial_design[0]
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    history: list[PowellConjugateDirectionsIteration] = []
    searches: list[BrentSearchResult] = []
    completed = subproblems = 0

    def minimize_line(current: ObjectiveEvaluation, direction: FloatArray) -> ObjectiveEvaluation:
        """Search both signs of a direction and keep the accepted observation."""
        nonlocal subproblems
        search = brent_search(
            evaluator,
            current.point,
            direction,
            1.0,
            minimum_step=-1.0,
            bounds=problem.bounds,
            starting_value=current.objective,
            options=options.line_search,
        )
        searches.append(search)
        subproblems += 1
        return current if search.accepted_evaluation is None else search.accepted_evaluation

    status, message = OptimizationStatus.MAX_ITERATIONS, "Reached max_iterations."
    initial_value = np.nan
    observation: ObjectiveEvaluation | None = None
    try:
        observation = evaluator.evaluate(initial)[1][0]
        initial_value = observation.objective
        for iteration in range(1, options.max_iterations + 1):
            start = observation
            basis = directions
            largest = 0.0
            index = 0
            searches.clear()
            for row, direction in enumerate(basis):
                before = observation.objective
                observation = minimize_line(observation, direction)
                if not searches[-1].interval_converged:
                    break
                decrease = before - observation.objective
                if decrease > largest:
                    largest, index = decrease, row
            if searches and not searches[-1].interval_converged:
                message = "Brent's search reached its iteration limit."
                break

            displacement = observation.point - start.point
            replaced = None
            beyond = None
            if 0.0 < largest < np.inf and np.any(displacement):
                # Clipping the extrapolation would invalidate Powell's equal-spacing test.
                with np.errstate(over="ignore"):
                    probe = observation.point + displacement
                if problem.bounds.contains(probe)[0] and np.any(probe != observation.point):
                    beyond = evaluator.scalar(probe)
            if beyond is not None and _powell_test(
                start.objective, observation.objective, beyond, largest
            ):
                proposed = _replace_direction(basis, index, displacement, width)
                if proposed is not None:
                    observation = minimize_line(observation, proposed[-1])
                    if not searches[-1].interval_converged:
                        message = "Brent's search reached its iteration limit."
                        break
                    directions = proposed
                    replaced = index

            history.append(
                PowellConjugateDirectionsIteration(
                    iteration=iteration,
                    point=observation.point,
                    objective_value=observation.objective,
                    evaluation=observation,
                    starting_point=start.point,
                    starting_objective_value=start.objective,
                    directions=basis,
                    line_searches=tuple(searches),
                    extrapolated_objective=beyond,
                    replaced_direction=replaced,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            completed = iteration
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status, message = OptimizationStatus.STOPPED, "Stopped by callback."
                break
            if not np.isfinite(observation.objective):
                status = OptimizationStatus.NO_FINITE_CANDIDATE
                message = "No direction produced a finite merit."
                break
            if start.objective - observation.objective < options.objective_tolerance:
                status = OptimizationStatus.CONVERGED
                message = "The merit change over a full cycle is below tolerance."
                break
    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = f"Evaluation budget denied a {error.callback_kind} batch."

    return ConstrainedOptimizationResult(
        problem=problem,
        point=initial if observation is None else observation.point,
        objective_value=np.nan if observation is None else observation.objective,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed,
        counts=EvaluationCounts(subproblems=subproblems),
        initial_point=initial,
        initial_objective_value=initial_value,
        history=tuple(history),
        final_constraints=None if observation is None else observation.constraints,
    )
