"""Nelder-Mead reflection, expansion, contraction, and shrink in a bounded box.

The worst of d+1 simplex vertices is reflected through the remaining centroid.
An especially good reflection is expanded; an unsuccessful reflection is
contracted, and failed contraction shrinks every non-best vertex. This is the
classical coefficient variant (1, 2, 1/2, 1/2), with configurable coefficients.
It needs only objective values and is distinct from linear-programming simplex.

Free coordinates are scaled to [0, 1]; fixed coordinates are excluded. Trial
coordinates are mirrored repeatedly into this box instead of clipped. Mirroring
changes classical unconstrained Nelder-Mead and can still flatten a simplex:
when its numerical rank is lost before geometric convergence, rebuild inward
coordinate vertices at its current scale. Convergence requires both small
simplex diameter and objective spread; it is not a stationarity certificate.
Only continuous finite boxes without nonlinear constraints are supported.

Examples
--------
>>> import numpy as np
>>> from designopt.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 0.3)**2,
...     initial_design=[1.0], lower=[0.0], upper=[1.0])
>>> result = nelder_mead(problem)
>>> bool(np.allclose(result.point, [0.3], atol=1e-5))
True
>>> result.history[0].simplex.flags.writeable
False

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point._accounting import account_evaluations
from designopt.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designopt.point.options import _validate_integer
from designopt.point.problem import FloatArray, OptimizationProblem, _normalize_real_fields
from designopt.point.results import (
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class NelderMeadOptions(ImmutableArrayRecord):
    """Simplex budgets, geometry, scalarization, and trace controls.

    ``initial_step`` is a fraction of each free bound width, in (0, 1].
    ``point_tolerance`` bounds the largest normalized vertex distance from the
    best; ``objective_tolerance`` bounds the scalar objective spread. Both must
    hold to converge. ``max_evaluations`` counts design rows, including simplex
    initialization. Reflection must be positive, expansion exceed one and
    reflection, and contraction/shrink lie strictly between zero and one.
    ``history_stride`` retains first, latest, and stride-aligned iterations;
    ``stop_callback`` still sees every completed iteration. ``evaluation``
    provides the usual objective scalarization policy.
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
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        _normalize_real_fields(self)
        """Validate controls before evaluating a user objective."""
        _validate_integer(self.max_iterations, "max_iterations", 0)
        _validate_integer(self.max_evaluations, "max_evaluations", 1)
        _validate_integer(self.history_stride, "history_stride", 1)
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
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class NelderMeadIteration(IterationRecord):
    """One completed simplex update, with self-contained geometry.

    ``starting_simplex`` and ``simplex`` are full physical designs before and
    after the update; ``simplex_objectives`` aligns with the latter. Evaluated
    trial designs and their scalar values are retained separately, including
    rejected trials. ``operation`` names reflection, expansion, inside/outside
    contraction, shrink, partial_shrink, or rebuild. ``simplex_diameter`` is
    the largest normalized distance from the best vertex after the update.
    All arrays are immutable snapshots.
    """

    starting_simplex: FloatArray
    simplex: FloatArray
    simplex_objectives: FloatArray
    trial_points: FloatArray
    trial_objectives: FloatArray
    operation: str
    simplex_diameter: float


@account_evaluations
def nelder_mead(
    problem: OptimizationProblem, *, options: NelderMeadOptions | None = None
) -> OptimizationResult:
    """Minimize a scalarized objective using a mirrored, bounded simplex.

    Parameters
    ----------
    problem : OptimizationProblem
        One starting point in a finite continuous box, without constraints.
    options : NelderMeadOptions | None
        Simplex controls; omitted values use the documented defaults.

    Returns
    -------
    OptimizationResult
        Best evaluated design, exact evaluation counts, and simplex trace.
        An incomplete initialization returns its best evaluated vertex with
        MAX_EVALUATIONS and zero completed iterations.
    """
    options = NelderMeadOptions() if options is None else options
    problem.require_continuous("nelder_mead")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("nelder_mead requires exactly one initial design.")
    if problem.constraints is not None:
        raise ValueError("nelder_mead does not support nonlinear constraints.")
    lower, width = problem.bounds.lower, problem.bounds.width
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(width)):
        raise ValueError("nelder_mead requires finite bounds and widths.")
    free = np.flatnonzero(width > 0.0)
    dimension = len(free)
    initial_point = problem.initial_design[0].copy()
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    normalized = (initial_point[free] - lower[free]) / width[free]
    simplex = np.tile(normalized, (dimension + 1, 1))
    for coordinate in range(dimension):
        direction = 1.0 if normalized[coordinate] <= 0.5 else -1.0
        step = min(options.initial_step, max(normalized[coordinate], 1 - normalized[coordinate]))
        simplex[coordinate + 1, coordinate] += direction * step
    evaluated_count = min(dimension + 1, options.max_evaluations)
    simplex = simplex[:evaluated_count]
    physical = np.tile(initial_point, (evaluated_count, 1))
    physical[:, free] = lower[free] + simplex * width[free]
    values, _ = evaluator.evaluate(physical)
    initial_value = float(values[0])
    history: list[NelderMeadIteration] = []
    trial_points: list[FloatArray] = []
    trial_values: list[float] = []

    # This closure shares the current trial log and the evaluator's counters.
    def evaluate_trial(candidate: FloatArray) -> tuple[FloatArray, float]:
        """Mirror a normalized trial and evaluate its physical design."""
        candidate = 1.0 - np.abs(np.remainder(candidate, 2.0) - 1.0)
        point = initial_point.copy()
        point[free] = lower[free] + width[free] * candidate
        objective, _ = evaluator.evaluate(point)
        trial_points.append(point)
        trial_values.append(float(objective[0]))
        return candidate, float(objective[0])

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
        for iteration in range(1, options.max_iterations + 1):
            ordering = np.argsort(values, kind="stable")
            simplex, values = simplex[ordering], values[ordering]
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
            if evaluator.objective_evaluations >= options.max_evaluations:
                status, message = OptimizationStatus.MAX_EVALUATIONS, "Objective budget reached."
                break
            starting = np.tile(initial_point, (dimension + 1, 1))
            starting[:, free] = lower[free] + simplex * width[free]
            trial_points.clear()
            trial_values.clear()

            if np.linalg.matrix_rank(simplex[1:] - simplex[0]) < dimension:
                if options.max_evaluations - evaluator.objective_evaluations < dimension:
                    status, message = OptimizationStatus.MAX_EVALUATIONS, "Rebuild budget reached."
                    break
                for coordinate in range(dimension):
                    candidate = simplex[0].copy()
                    direction = 1.0 if candidate[coordinate] <= 0.5 else -1.0
                    step = min(max(diameter, options.point_tolerance), 0.5)
                    candidate[coordinate] += direction * step
                    simplex[coordinate + 1], values[coordinate + 1] = evaluate_trial(candidate)
                operation = "rebuild"
            else:
                centroid = np.mean(simplex[:-1], axis=0)
                reflected, reflected_value = evaluate_trial(
                    centroid + options.reflection * (centroid - simplex[-1])
                )
                operation = "reflection"
                remaining = options.max_evaluations - evaluator.objective_evaluations
                if reflected_value < values[0] and remaining:
                    expanded, expanded_value = evaluate_trial(
                        centroid + options.expansion * (reflected - centroid)
                    )
                    if expanded_value < reflected_value:
                        simplex[-1], values[-1] = expanded, expanded_value
                        operation = "expansion"
                    else:
                        simplex[-1], values[-1] = reflected, reflected_value
                elif reflected_value < values[-2] or remaining == 0:
                    if reflected_value < values[-1]:
                        simplex[-1], values[-1] = reflected, reflected_value
                else:
                    outside = reflected_value < values[-1]
                    anchor = reflected if outside else simplex[-1]
                    contracted, contracted_value = evaluate_trial(
                        centroid + options.contraction * (anchor - centroid)
                    )
                    threshold = reflected_value if outside else values[-1]
                    contraction_accepted = (
                        contracted_value <= threshold if outside else contracted_value < threshold
                    )
                    if contraction_accepted:
                        simplex[-1], values[-1] = contracted, contracted_value
                        operation = "outside_contraction" if outside else "inside_contraction"
                    else:
                        operation = "shrink"
                        for vertex in range(1, dimension + 1):
                            if evaluator.objective_evaluations >= options.max_evaluations:
                                operation = "partial_shrink"
                                break
                            simplex[vertex], values[vertex] = evaluate_trial(
                                simplex[0] + options.shrink * (simplex[vertex] - simplex[0])
                            )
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
            _retain_history(history, options.history_stride)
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
            if evaluator.objective_evaluations >= options.max_evaluations:
                status, message = OptimizationStatus.MAX_EVALUATIONS, "Objective budget reached."
                break
    best = int(np.argmin(values))
    point = initial_point.copy()
    point[free] = lower[free] + simplex[best] * width[free]
    return OptimizationResult(
        problem=problem,
        point=point,
        objective_value=float(values[best]),
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed,
        counts=EvaluationCounts(objective=evaluator.objective_evaluations),
        initial_point=initial_point,
        initial_objective_value=initial_value,
        history=tuple(history),
    )
