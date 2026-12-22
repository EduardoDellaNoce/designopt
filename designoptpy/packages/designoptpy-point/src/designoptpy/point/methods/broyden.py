# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Broyden's rank-one methods for square nonlinear systems.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

For a smooth residual F, Newton's step solves J d = -F. Broyden (1965) uses
the change y in F over the last accepted step s to save Jacobian evaluations.
The "good" update makes the smallest change in Frobenius norm to the Jacobian
model B that gives B s = y. The "bad" update applies the same principle to
the inverse model H, with H y = s. The names identify the formulas. Either
can lose accuracy, especially near a singular Jacobian.
For singular systems the direct solve falls back to least squares. The
inverse model starts from the Moore-Penrose pseudoinverse.

The derivative-free line search of Li and Fukushima (2000) uses Euclidean norms.
It accepts a step s when ||F(x + s)|| <= (1 + eta) ||F(x)|| - sigma ||s||².
The positive allowances eta decrease geometrically, so their sum is finite.
This permits temporary increases when the model gives a poor direction.
A failed search continues at smaller steps. Two consecutive failures trigger
a restart from finite differences. A tiny accepted step also triggers a
fresh model. Failure or another tiny step after a restart ends the search.

The solver removes outward direction components at active bounds and limits
the step to the first bound. Projection and singular models can prevent
progress. Only the residual infinity norm tests for a root. See
:class:`~designoptpy.point.equations.EquationResult` for the separate check
at a stationary non-root.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point.equations import EquationProblem
>>> system = EquationProblem(lambda points: points**2 - 4, np.array([1.0]))
>>> answer = broyden(system)
>>> answer.success and np.allclose(answer.point, [2.0])
True
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point.equations import (
    EquationOptions,
    EquationProblem,
    EquationResult,
    _EquationEvaluator,
    _residual_norm,
)
from designoptpy.point.methods._gradient import _bounded_step_point, _budget_message
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    IterationRecord,
    OptimizationStatus,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class BroydenOptions(EquationOptions):
    """Secant update and line search controls for :func:`broyden`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    See :class:`~designoptpy.point.equations.EquationOptions` for the inherited controls.

    Attributes
    ----------
    update : {"good", "bad"}, default="good"
        "good" solves with a Jacobian model. "bad" multiplies by an inverse model.
        Tradeoff: inverse updates avoid repeated solves but can amplify roundoff.
    initial_allowance : float, default=0.1
        Positive finite first allowance eta. Each search halves it.
    sufficient_decrease : float, default=1e-4
        Positive finite penalty sigma on the squared step length.
    max_backtracks : int, default=64
        Maximum number of halvings per search, at least zero.
    update_tolerance : float, default=1e-14
        Skip a secant denominator at or below this fraction of the larger squared
        endpoint norm. The endpoints are designs for "good" and residuals for "bad".
        The fraction is in [0, 1).

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or lies outside its domain.
    """

    update: str = "good"
    initial_allowance: float = 0.1
    sufficient_decrease: float = 1e-4
    max_backtracks: int = 64
    update_tolerance: float = 1e-14

    def __post_init__(self) -> None:
        """Validate the common controls and both secant policies."""
        EquationOptions.__post_init__(self)
        object.__setattr__(
            self, "update", parse_choice(self.update, ("good", "bad"), name="update")
        )
        validate_integer(self.max_backtracks, "max_backtracks", minimum=0)
        for name in ("initial_allowance", "sufficient_decrease"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not 0.0 <= self.update_tolerance < 1.0:
            raise ValueError("update_tolerance must lie in [0, 1).")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BroydenIteration(IterationRecord):
    """One completed line search and its secant update.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    starting_point : FloatArray
        Design before the search, shape (n,).
    residuals : FloatArray
        Residuals at the retained design ``point``, shape (n,).
    update : str
        Model type, "good" or "bad".
    model : FloatArray
        Jacobian ("good") or inverse ("bad") used for this search, shape (n, n).
        Empty when ``retain_derivatives=False``.
    search_direction : FloatArray
        Direction after removing outward components, shape (n,).
    step_size : float
        Accepted multiplier, or zero if the search failed.
    trials : int
        Number of trial residual evaluations in this search.
    allowance : float
        Relative allowance eta used in this search.
    updated : bool
        The accepted step supplied a rank-one update.
    restarted : bool
        This search used a fresh model after repeated failure or a small accepted step.
    """

    starting_point: FloatArray
    residuals: FloatArray
    update: str
    model: FloatArray
    search_direction: FloatArray
    step_size: float
    trials: int
    allowance: float
    updated: bool
    restarted: bool


def _secant_update(
    model: FloatArray,
    point: FloatArray,
    trial: FloatArray,
    residuals: FloatArray,
    values: FloatArray,
    options: BroydenOptions,
) -> FloatArray | None:
    """Apply the least-change correction with a normalized secant to avoid squaring."""
    step = trial - point
    change = values - residuals
    if options.update == "good":
        argument, target = step, change
        scale = max(math.hypot(*point), math.hypot(*trial))
    else:
        argument, target = change, step
        scale = max(math.hypot(*residuals), math.hypot(*values))
    length = math.hypot(*argument)
    if not math.isfinite(length) or length <= math.sqrt(options.update_tolerance) * scale:
        return None
    unit = argument / length
    correction = target / length - model @ unit
    return np.asarray(model + np.outer(correction, unit))


def broyden(problem: EquationProblem, *, options: BroydenOptions | None = None) -> EquationResult:
    """Find a root by updating a dense Jacobian or its inverse between searches.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : EquationProblem
        Square residual model, initial design, optional Jacobian and box bounds.
    options : BroydenOptions | None, default=None
        None uses the defaults of :class:`BroydenOptions`.

    Returns
    -------
    EquationResult
        Last accepted design and evidence. Each direction calculation counts as
        one subproblem. History holds :class:`BroydenIteration` records.

    Raises
    ------
    TypeError
        The problem or options have the wrong type.
    ValueError
        A callback returns invalid residuals or an invalid Jacobian.
    """
    if not isinstance(problem, EquationProblem):
        raise TypeError("broyden requires EquationProblem.")
    options = BroydenOptions() if options is None else options
    if not isinstance(options, BroydenOptions):
        raise TypeError("options must be BroydenOptions.")
    started = perf_counter()
    evaluator = _EquationEvaluator(problem, options)
    bounds = evaluator.bounds
    point = problem.initial_design.copy()
    residuals: FloatArray | None = None
    initial_value = float("nan")
    history: list[BroydenIteration] = []
    completed = subproblems = failures = 0
    model: FloatArray | None = None
    stagnant = False
    allowance = options.initial_allowance
    status, message = OptimizationStatus.MAX_ITERATIONS, "Maximum iterations reached."
    try:
        residuals = evaluator.residual(point)
        initial_value = _residual_norm(residuals)
        while True:
            if _residual_norm(residuals) <= options.residual_tolerance:
                status, message = OptimizationStatus.CONVERGED, "Residuals are within tolerance."
                break
            if completed >= options.max_iterations and not stagnant:
                break
            norm = math.hypot(*residuals)
            if not math.isfinite(norm):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The Euclidean residual norm is not representable."
                break
            restart = failures == 2 or stagnant
            if model is None or restart:
                jacobian, gradient_norm = evaluator.jacobian(
                    point, residuals, force_numerical=failures == 2
                )
                # Cancellation in a numerical restart can hide a nonzero derivative.
                if (
                    failures == 2
                    and problem.jacobian is not None
                    and gradient_norm is not None
                    and gradient_norm <= options.gradient_tolerance
                ):
                    _, gradient_norm = evaluator.jacobian(point, residuals)
                if gradient_norm is None:
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "The projected residual gradient is unavailable."
                    break
                if gradient_norm <= options.gradient_tolerance:
                    status = OptimizationStatus.RESIDUAL_STATIONARY
                    message = "A fresh Jacobian confirms residual stationarity."
                    break
                if stagnant and history[-1].restarted:
                    status = OptimizationStatus.STALLED
                    message = "The step is small with a nonstationary residual."
                    break
                if completed >= options.max_iterations:
                    break
                model = jacobian
            subproblems += 1
            try:
                with np.errstate(over="ignore", invalid="ignore"):
                    if options.update == "good":
                        try:
                            direction = np.linalg.solve(model, -residuals)
                        except np.linalg.LinAlgError:
                            direction = np.linalg.lstsq(model, -residuals, rcond=None)[0]
                    else:
                        if completed == 0 or restart:
                            model = np.linalg.pinv(model)
                        direction = -(model @ residuals)
            except np.linalg.LinAlgError:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The model factorization failed."
                break
            if not np.all(np.isfinite(direction)):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The secant model produced a nonfinite direction."
                break
            outward = ((point <= bounds.lower) & (direction < 0)) | (
                (point >= bounds.upper) & (direction > 0)
            )
            direction[outward] = 0.0
            with np.errstate(over="ignore"):
                fraction = min(1.0, float(bounds.maximum_step(point, direction)[0]))
            if failures == 1:
                # Resume at the next untested step after the first failed search.
                fraction = math.ldexp(fraction, -options.max_backtracks - 1)

            trials = 0
            endpoint, values = point, residuals
            for _ in range(options.max_backtracks + 1):
                with np.errstate(over="ignore"):
                    candidate = point + fraction * direction
                if np.all(np.isfinite(candidate)):
                    trial = _bounded_step_point(point, fraction, direction, bounds)
                    if np.array_equal(trial, point):
                        break
                    trial_values = evaluator.residual(trial)
                    trials += 1
                    # Divide the Li-Fukushima test by the current norm before squaring.
                    penalty = math.sqrt(options.sufficient_decrease) * (
                        math.hypot(*(trial - point)) / math.sqrt(norm)
                    )
                    change = math.hypot(*trial_values) - norm
                    if change / norm <= allowance - penalty * penalty:
                        endpoint, values = trial, trial_values
                        break
                fraction *= 0.5

            accepted = endpoint is not point
            next_model = None
            if accepted and _residual_norm(values) > options.residual_tolerance:
                with np.errstate(over="ignore", invalid="ignore"):
                    next_model = _secant_update(model, point, endpoint, residuals, values, options)
            completed += 1
            history.append(
                BroydenIteration(
                    iteration=completed,
                    starting_point=point,
                    point=endpoint,
                    objective_value=_residual_norm(values),
                    residuals=values,
                    update=options.update,
                    model=model if options.retain_derivatives else np.empty((0, 0)),
                    search_direction=direction,
                    step_size=fraction if accepted else 0.0,
                    trials=trials,
                    allowance=allowance,
                    updated=next_model is not None,
                    restarted=restart,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            stagnant = accepted and math.hypot(*(endpoint - point)) <= options.step_tolerance * (
                1 + math.hypot(*point)
            )
            point, residuals = endpoint, values
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status, message = OptimizationStatus.STOPPED, "Stopped by callback."
                break
            if not accepted and restart:
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = "The restarted line search found no acceptable step."
                break
            if next_model is not None:
                if not np.all(np.isfinite(next_model)):
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "The secant update produced a nonfinite model."
                    break
                model = next_model
            failures = 0 if accepted else failures + 1
            allowance = max(math.ulp(0.0), allowance * 0.5)
    except EvaluationBudgetExceededError as error:
        status, message = OptimizationStatus.MAX_EVALUATIONS, _budget_message(error)
    return evaluator.result(
        point=point,
        residuals=residuals,
        initial_value=initial_value,
        status=status,
        message=message,
        n_iterations=completed,
        history=history,
        subproblems=subproblems,
        started=started,
    )
