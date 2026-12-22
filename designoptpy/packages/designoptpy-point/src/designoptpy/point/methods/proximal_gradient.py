# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Proximal gradient with backtracking and optional Nesterov acceleration.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

The iterative shrinkage-thresholding algorithm (ISTA) minimizes the sum f + g
of :mod:`designoptpy.point.composite`. It keeps g exact and replaces f near y
by its tangent plus a quadratic penalty on displacement. For curvature L, the
minimizer of this model is ``prox(y - ∇f(y)/L, 1/L)``. Backtracking increases L
until the model bounds the objective from above at its minimizer. A Lipschitz
continuous gradient of f guarantees this for sufficiently large L.

ISTA builds each model at the last accepted design. The fast version (FISTA)
extrapolates along the last displacement. With only a box indicator for g,
this gives Nesterov's accelerated projected gradient. For convex f with a
minimizer of f + g, the standard FISTA bound on the objective gap decreases
quadratically in the iteration count. This bound assumes uninterrupted
acceleration. Adaptive restart discards momentum after an objective rise or
when the displacement points along the gradient mapping at y. A restart
keeps the accepted design, so the objective can rise. Extrapolation outside
the box always triggers a restart before any callback sees that design.

Stationarity uses the Euclidean gradient mapping norm at the accepted design.
For g identically zero, this is the smooth gradient norm. With a box indicator
the mapping and projected gradient have the same zeros. Near a bound the
mapping can be small even for a large gradient toward that bound. The test
has its own tolerance and gives no bound on the objective gap.

References
----------
Beck and Teboulle (2009), A Fast Iterative Shrinkage-Thresholding Algorithm
for Linear Inverse Problems, doi:10.1137/080716542.
O'Donoghue and Candès (2015), Adaptive Restart for Accelerated Gradient
Schemes, https://arxiv.org/abs/1204.3982, equation (12).

Examples
--------
>>> import numpy as np
>>> from designoptpy.point.composite import CompositeProblem, prox_l1
>>> from designoptpy.point.methods.proximal_gradient import proximal_gradient
>>> target = np.array([3., -0.5])
>>> problem = CompositeProblem(
...     lambda x: 0.5 * np.sum((x - target)**2, axis=1), lambda x: x - target,
...     prox_l1, lambda x: np.abs(x).sum(axis=1), np.zeros(2),
... )
>>> result = proximal_gradient(problem)
>>> result.success and np.allclose(result.point, [2., 0.])
True
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from time import perf_counter
from typing import Literal

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point.composite import CompositeProblem, _CompositeEvaluator, _LostShrinkageError
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.methods._gradient import _budget_message
from designoptpy.point.problem import _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class ProximalGradientOptions(ImmutableArrayRecord):
    """Controls for proximal gradient and its stationarity test.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    acceleration : {"none", "fista"}, default="fista"
        Use ISTA ("none") or extrapolate ("fista"). Extrapolation can cost an extra
        objective row and smooth gradient per iteration.
    restart : {"none", "function", "gradient"}, default="function"
        Adaptive restart rule for FISTA. "function" tests an increase in f + g.
        "gradient" tests a positive inner product of the mapping and displacement.
        "none" disables adaptive restarts. ISTA uses no momentum.
    initial_lipschitz : float, default=1.0
        Initial curvature L. Both L and its reciprocal must be finite and positive.
        Each search starts with the last accepted L.
    backtracking_factor : float, default=2.0
        Finite multiplier greater than one for L after a failed model test.
    max_backtracking_trials : int, default=60
        Positive maximum number of model tests per iteration.
    mapping_tolerance : float, default=1e-6
        Finite nonnegative relative tolerance. The absolute threshold is this value
        times the larger of one and the initial mapping norm at the initial curvature.
    max_iterations : int, default=500
        Nonnegative limit on accepted steps. Zero evaluates only the starting objective.
    max_evaluations : int | None, default=None
        Nonnegative cap on paired objective rows. None uses only the problem budget.
        The smaller limit applies.
    retain_derivatives : bool, default=True
        Keep the smooth gradient in each record. False stores an empty vector.
    history_stride : int, default=1
        Positive spacing between retained records. Keep the first and latest as well.
    history_limit : int | None, default=None
        Positive cap on retained records, newest first in priority. None keeps all selected.
    stop_callback : StopCallback | None, default=None
        Receives every accepted step before the stop tests. True requests a stop.

    Raises
    ------
    TypeError, ValueError
        A control has an invalid type or value.
    """

    acceleration: Literal["none", "fista"] = "fista"
    restart: Literal["none", "function", "gradient"] = "function"
    initial_lipschitz: float = 1.0
    backtracking_factor: float = 2.0
    max_backtracking_trials: int = 60
    mapping_tolerance: float = 1e-6
    max_iterations: int = 500
    max_evaluations: int | None = None
    retain_derivatives: bool = True
    history_stride: int = 1
    history_limit: int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check all controls before starting the first evaluation."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_backtracking_trials, "max_backtracking_trials", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.max_evaluations is not None:
            validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if (
            not isfinite(self.initial_lipschitz)
            or self.initial_lipschitz <= 0.0
            or not isfinite(1.0 / self.initial_lipschitz)
        ):
            raise ValueError("initial_lipschitz and its reciprocal must be finite and positive.")
        if not isfinite(self.backtracking_factor) or self.backtracking_factor <= 1.0:
            raise ValueError("backtracking_factor must be finite and greater than one.")
        if not isfinite(self.mapping_tolerance) or self.mapping_tolerance < 0.0:
            raise ValueError("mapping_tolerance must be finite and nonnegative.")
        for name, choices in (
            ("acceleration", ("none", "fista")),
            ("restart", ("none", "function", "gradient")),
        ):
            object.__setattr__(self, name, parse_choice(getattr(self, name), choices, name=name))
        if not isinstance(self.retain_derivatives, bool):
            raise TypeError("retain_derivatives must be a boolean.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ProximalGradientIteration(IterationRecord):
    """One accepted step and the momentum decision for the next model.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    starting_point, model_point : FloatArray
        Previous accepted design and model center y, each of shape (d,).
    gradient : FloatArray
        Smooth gradient at y, shape (d,). Empty when derivative retention is off.
    lipschitz : float
        Accepted positive curvature L.
    backtracks : int
        Number of rejected models before acceptance.
    restarted : bool
        True if the solver discarded momentum for the next step.
    mapping_norm : float
        Euclidean mapping norm at ``point`` with step 1/L. Infinity means unavailable.
    """

    starting_point: FloatArray
    model_point: FloatArray
    gradient: FloatArray
    lipschitz: float
    backtracks: int
    restarted: bool
    mapping_norm: float


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ProximalGradientResult(OptimizationResult):
    """Last accepted design and the composite stationarity evidence.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    composite_problem : CompositeProblem
        Original callbacks and budget. The inherited ``problem`` is its scalar adapter.
    mapping_norm : float | None
        Euclidean mapping norm at ``point``, with the last accepted or initial curvature.
        Infinity means unavailable. None means the solver evaluated no gradient.
    mapping_threshold : float | None
        Absolute threshold from :class:`ProximalGradientOptions`, if available.
        CONVERGED requires a finite objective and a finite norm at most this threshold.
    history : tuple[ProximalGradientIteration, ...]
        Retained steps in acceptance order.
    """

    composite_problem: CompositeProblem
    mapping_norm: float | None
    mapping_threshold: float | None
    history: tuple[ProximalGradientIteration, ...]


def proximal_gradient(
    problem: CompositeProblem, *, options: ProximalGradientOptions | None = None
) -> ProximalGradientResult:
    """Minimize a smooth term plus a convex term with a known proximal operator.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : CompositeProblem
        One continuous design. Callbacks take one design per row and return one scalar
        or vector per row. The proximal operator must include any box indicator.
    options : ProximalGradientOptions | None
        None uses the defaults.

    Returns
    -------
    ProximalGradientResult
        A failed model search gives NO_FEASIBLE_STEP. An unavailable mapping or
        unrepresentable curvature gives NUMERICAL_ERROR. A step lost to rounding
        during backtracking gives NO_REPRESENTABLE_PROGRESS.

    Raises
    ------
    TypeError, ValueError
        Invalid problem, options or callback outputs, including a proximal result
        outside the domain of the nonsmooth term.
    """
    start = perf_counter()
    if not isinstance(problem, CompositeProblem):
        raise TypeError("problem must be a CompositeProblem.")
    options = ProximalGradientOptions() if options is None else options
    if type(options) is not ProximalGradientOptions:
        raise TypeError("options must be ProximalGradientOptions.")
    evaluator = _CompositeEvaluator(problem, options.max_evaluations)
    history: list[ProximalGradientIteration] = []
    completed = 0
    current = y = problem.initial_design
    value = initial_value = float("nan")
    norm: float | None = None
    threshold: float | None = None
    lipschitz = options.initial_lipschitz
    momentum = 1.0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    try:
        smooth, term = evaluator.values(current)
        initial_value = value = smooth + term
        if options.max_iterations:
            gradient = evaluator.gradient(current)
            norm = evaluator.mapping_norm(current, gradient, 1.0 / lipschitz)
            scale = options.mapping_tolerance * max(1.0, norm)
            if isfinite(norm) and isfinite(scale):
                threshold = scale

        while norm is not None:
            if not isfinite(norm) or threshold is None:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The gradient mapping or its threshold is unavailable."
                break
            if isfinite(value) and norm <= threshold:
                status = OptimizationStatus.CONVERGED
                message = f"Gradient mapping norm {norm:.3g} is within {threshold:.3g}."
                break
            if completed == options.max_iterations:
                break

            # Without extrapolation the stationarity check already supplied the gradient.
            if np.array_equal(y, current):
                model_value, model_gradient = smooth, gradient
            else:
                model_value, _ = evaluator.values(y)
                model_gradient = evaluator.gradient(y)

            accepted = False
            for backtracks in range(options.max_backtracking_trials):
                if backtracks:
                    lipschitz *= options.backtracking_factor
                    if not isfinite(lipschitz):
                        status = OptimizationStatus.NUMERICAL_ERROR
                        message = "Backtracking curvature overflowed."
                        break
                step = 1.0 / lipschitz
                with np.errstate(over="ignore", under="ignore"):
                    shifted = y - step * model_gradient
                if not np.all(np.isfinite(shifted)):
                    continue
                try:
                    trial = evaluator.prox(shifted, step)
                except _LostShrinkageError:
                    status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
                    message = "The proximal reduction is too small to represent."
                    break
                if np.array_equal(trial, current) and np.array_equal(y, current):
                    status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
                    message = "The proximal step cannot change the stored design."
                    break
                trial_smooth, trial_term = evaluator.values(trial)
                if not isfinite(trial_term):
                    raise ValueError("prox must return a design in the domain of nonsmooth_value.")

                # The exact nonsmooth term cancels on both sides of the model test.
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    delta = trial - y
                    linear = model_gradient @ delta
                    penalty = 0.5 * (lipschitz * delta) @ delta
                    upper = model_value + linear + penalty
                if isfinite(upper) and trial_smooth <= upper:
                    accepted = True
                    break
            else:
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = "No trial met the quadratic upper bound."
            if not accepted:
                break

            previous, previous_value = current, value
            current, smooth = trial, trial_smooth
            value = smooth + trial_term
            gradient = evaluator.gradient(current)
            norm = evaluator.mapping_norm(current, gradient, step)

            next_y = current
            restarted = False
            if options.acceleration == "fista":
                next_momentum = (1.0 + sqrt(1.0 + 4.0 * momentum**2)) / 2.0
                with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                    displacement = current - previous
                    if options.restart == "function":
                        restarted = value > previous_value
                    elif options.restart == "gradient":
                        alignment = (y - current) @ displacement
                        restarted = not isfinite(alignment) or bool(alignment > 0.0)
                    if not restarted:
                        next_y = current + ((momentum - 1.0) / next_momentum) * displacement
                        restarted = not np.all(np.isfinite(next_y)) or (
                            problem.bounds is not None and not problem.bounds.contains(next_y)[0]
                        )
                if restarted:
                    next_y, next_momentum = current, 1.0
                momentum = next_momentum

            completed += 1
            history.append(
                ProximalGradientIteration(
                    iteration=completed,
                    starting_point=previous,
                    point=current,
                    objective_value=value,
                    model_point=y,
                    gradient=model_gradient if options.retain_derivatives else np.empty(0),
                    lipschitz=lipschitz,
                    backtracks=backtracks,
                    restarted=restarted,
                    mapping_norm=norm,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            y = next_y
    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)

    feasible = evaluator.feasible(current, value)
    return ProximalGradientResult(
        problem=problem.to_optimization_problem(),
        composite_problem=problem,
        point=current,
        objective_value=value,
        initial_point=problem.initial_design,
        initial_objective_value=initial_value,
        history=tuple(history),
        n_iterations=completed,
        status=status,
        success=status is OptimizationStatus.CONVERGED and feasible is True,
        feasible=feasible,
        message=message,
        counts=evaluator.counts(),
        mapping_norm=norm,
        mapping_threshold=threshold,
        evaluation_options=EvaluationOptions(),
        elapsed_seconds=perf_counter() - start,
    )
