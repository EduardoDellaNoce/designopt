# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Projected stochastic gradient descent on a finite mean loss.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

An epoch visits each sample once in random order. Each mini-batch estimates
the gradient from its sample rows at one design. A short last batch also
makes one update. Projection clips each step to the box. Smaller batches
make more updates per epoch, but their gradients can vary more.

Stochastic gradient descent (SGD) subtracts the scaled gradient. Momentum
adds a fraction of the last displacement to carry progress across batches.
Nesterov momentum samples the gradient at the projected lookahead design.
AdaGrad divides each component by the root sum of its past squared gradients.
Root mean square propagation (RMSProp) uses an exponential average instead,
so old gradients lose influence.

Adaptive moment estimation (Adam) scales an exponential mean gradient by
the root mean square. Bias correction compensates for both averages starting
at zero. Adam can fail to converge even on convex problems. In Reddi, Kale
and Kumar (2018, section 3), rare large gradients lose influence too fast.
AMSGrad fixes this case by keeping the largest second moment per coordinate.
These rules give no general convergence guarantee for a finite run.

The losses must be differentiable. Only a fresh full gradient can establish
stationarity under the box constraints. A small batch gradient gives no such
evidence. See :mod:`designoptpy.point.stochastic` for the stationarity test.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point.stochastic import StochasticProblem
>>> from designoptpy.point.methods.stochastic_gradient import (
...     StochasticGradientOptions, stochastic_gradient,
... )
>>> targets = np.array([1., 3., 5.])
>>> problem = StochasticProblem(
...     lambda x, i: 0.5 * (x[:, 0] - targets[i]) ** 2,
...     lambda x, i: x - targets[i, None],
...     n_samples=3, initial_design=np.array([0.]),
... )
>>> options = StochasticGradientOptions(max_iterations=1, learning_rate=1., rng=7)
>>> result = stochastic_gradient(problem, options=options)
>>> result.point.tolist(), result.success
([3.0], True)
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Literal

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.options import _validate_rng
from designoptpy.point.problem import Bounds, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)
from designoptpy.point.stochastic import StochasticProblem, _mean, _StochasticEvaluator


@dataclass(frozen=True, slots=True, eq=False)
class StochasticGradientOptions(ImmutableArrayRecord):
    """Update rule, epoch limits and diagnostics for :func:`stochastic_gradient`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    update : str, default="sgd"
        One of "sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "amsgrad".
    learning_rate : float, default=0.01
        Positive finite initial multiplier. A large value can destabilize training.
    schedule : str, default="constant"
        Multiplier of the initial rate at epoch k, starting at k = 1.
        "constant" uses 1. "inverse-time" uses 1/k.
        "cosine" uses cos²(π(k - 1) / (2 max_iterations)).
    batch_size : int, default=32
        Positive maximum number of sample rows per update.
    momentum : float, default=0.9
        Fraction in [0, 1) of the last displacement for "momentum" and "nesterov".
    beta1 : float, default=0.9
        Retained first moment fraction in [0, 1) for Adam and AMSGrad.
    beta2 : float, default=0.999
        Retained second moment fraction in [0, 1) for RMSProp, Adam and AMSGrad.
    epsilon : float, default=1e-8
        Positive finite offset added after the square root in adaptive rules.
    max_iterations : int, default=100
        Number of epochs, at least zero. Zero skips training.
    max_evaluations : int | None, default=None
        Nonnegative cap on total sample rows, subject to the problem budget.
        None adds no cap. Each epoch uses one loss and one gradient per sample.
        The final objective costs another full pass.
    gradient_tolerance : float, default=1e-6
        Finite nonnegative multiplier of the initial stationarity scale.
    final_stationarity_check : bool, default=True
        Evaluate the full projected gradient at the initial and final designs.
        Tradeoff: False saves two full passes and leaves stationarity unknown.
    record_full_objective : bool, default=False
        Evaluate the full objective at each epoch endpoint. The last value also
        supplies the result. Tradeoff: True costs one extra pass per earlier epoch.
    history_stride : int, default=1
        Positive spacing of retained epochs. Keep the first and latest as well.
    history_limit : int | None, default=None
        Maximum number of recent records, at least one. None removes this limit.
    rng : Generator | int | None, default=None
        NumPy random generator, nonnegative seed, or None for fresh entropy.
    stop_callback : StopCallback | None, default=None
        Receives every completed epoch before qualification. True stops the run.

    Raises
    ------
    TypeError, ValueError
        A field has the wrong type or lies outside its domain.
    """

    update: Literal["sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "amsgrad"] = "sgd"
    learning_rate: float = 0.01
    schedule: Literal["constant", "inverse-time", "cosine"] = "constant"
    batch_size: int = 32
    momentum: float = 0.9
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    max_iterations: int = 100
    max_evaluations: int | None = None
    gradient_tolerance: float = 1e-6
    final_stationarity_check: bool = True
    record_full_objective: bool = False
    history_stride: int = 1
    history_limit: int | None = None
    rng: Generator | int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check all settings before sampling."""
        _normalize_real_fields(self)
        validate_integer(self.batch_size, "batch_size", minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.max_evaluations is not None:
            validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        for name in ("learning_rate", "epsilon"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        for name in ("momentum", "beta1", "beta2"):
            if not 0.0 <= getattr(self, name) < 1.0:
                raise ValueError(f"{name} must lie in [0, 1).")
        if not math.isfinite(self.gradient_tolerance) or self.gradient_tolerance < 0:
            raise ValueError("gradient_tolerance must be finite and nonnegative.")
        for name in ("record_full_objective", "final_stationarity_check"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        rules = ("sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "amsgrad")
        object.__setattr__(self, "update", parse_choice(self.update, rules, name="update"))
        object.__setattr__(
            self,
            "schedule",
            parse_choice(self.schedule, ("constant", "inverse-time", "cosine"), name="schedule"),
        )
        _validate_rng(self.rng)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class StochasticGradientIteration(IterationRecord):
    """One completed epoch and its mini-batch diagnostics.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    objective_value : float
        Full mean loss at the epoch endpoint. NaN if tracking is off or the budget denies it.
    mean_batch_loss : float
        Mean of batch losses weighted by sample count at the gradient evaluation designs.
    gradient_norm : float
        Infinity norm of the last mini-batch gradient before the update and projection.
    learning_rate : float
        Scheduled rate for this epoch, before any adaptive scaling.
    counts : EvaluationCounts
        Cumulative work through this epoch, before final checks.
    """

    mean_batch_loss: float
    gradient_norm: float
    learning_rate: float
    counts: EvaluationCounts


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class StochasticGradientResult(OptimizationResult):
    """Last projected design and full-gradient evidence after stochastic updates.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    CONVERGED requires a successful full-gradient check. A failed check gives
    STALLED. Without the check, completing the epochs gives MAX_ITERATIONS.
    STOPPED takes priority over final checks. A denied batch gives MAX_EVALUATIONS.

    Attributes
    ----------
    stochastic_problem : StochasticProblem
        Original sample callbacks. The inherited scalar problem evaluates the full loss.
    projected_gradient_norm : float | None
        Infinity norm of the final projected full gradient, or None without a check.
        A mean just above the cutoff rounds up if needed to preserve the comparison.
        A nonzero mean that rounds to zero makes the norm unavailable (+inf).
    objective_value : float
        Full loss at the last update, including any partial epoch. NaN when unavailable,
        for example after a denied batch or callback stop without full objective tracking.
    initial_objective_value : float
        Full initial loss when observed, otherwise NaN.
    history : tuple[StochasticGradientIteration, ...]
        Retained records of completed epochs, in order.
    """

    stochastic_problem: StochasticProblem
    projected_gradient_norm: float | None
    history: tuple[StochasticGradientIteration, ...] = ()


@dataclass(frozen=True, slots=True)
class _FullObjective:
    """Evaluate scalar designs outside the training budget for later inspection."""

    problem: StochasticProblem

    def __call__(self, points: FloatArray) -> FloatArray:
        evaluator = _StochasticEvaluator(self.problem)
        return np.array([evaluator.objective(row) for row in points])


def _learning_rate(options: StochasticGradientOptions, epoch: int) -> float:
    if options.schedule == "inverse-time":
        return options.learning_rate / epoch
    if options.schedule == "cosine":
        phase = (epoch - 1) / options.max_iterations
        return options.learning_rate * math.cos(math.pi * phase / 2) ** 2
    return options.learning_rate


class _NonfiniteUpdateError(ArithmeticError):
    """Arithmetic failed in the update itself."""


@contextmanager
def _checked_update() -> Iterator[None]:
    """Catch overflow before clipping, and let callback exceptions propagate."""
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            yield
    except FloatingPointError as error:
        raise _NonfiniteUpdateError from error


class _Updates:
    """Keep displacement or gradient moments across epoch boundaries."""

    def __init__(self, point: FloatArray, options: StochasticGradientOptions) -> None:
        self.options = options
        self.first = np.zeros_like(point)
        self.second = np.zeros_like(point)
        self.maximum = np.zeros_like(point)
        self.step = 0

    def _sgd(self, gradient: FloatArray, rate: float) -> FloatArray:
        return -rate * gradient

    def _momentum(self, gradient: FloatArray, rate: float) -> FloatArray:
        return self.options.momentum * self.first - rate * gradient

    def _nesterov(self, point: FloatArray, bounds: Bounds) -> FloatArray:
        """Sample the gradient where the previous displacement would carry the design."""
        lookahead = point + self.options.momentum * self.first
        return np.clip(lookahead, bounds.lower, bounds.upper)

    def _adagrad(self, gradient: FloatArray) -> FloatArray:
        self.second += gradient**2
        return gradient / (np.sqrt(self.second) + self.options.epsilon)

    def _rmsprop(self, gradient: FloatArray) -> FloatArray:
        beta2 = self.options.beta2
        self.second = beta2 * self.second + (1 - beta2) * gradient**2
        return gradient / (np.sqrt(self.second) + self.options.epsilon)

    def _moments(self, gradient: FloatArray) -> None:
        beta1, beta2 = self.options.beta1, self.options.beta2
        self.first = beta1 * self.first + (1 - beta1) * gradient
        self.second = beta2 * self.second + (1 - beta2) * gradient**2

    def _adam(self, gradient: FloatArray, epsilon: float) -> FloatArray:
        self._moments(gradient)
        return self.first / (np.sqrt(self.second) + epsilon)

    def _amsgrad(self, gradient: FloatArray, epsilon: float) -> FloatArray:
        self._moments(gradient)
        self.maximum = np.maximum(self.maximum, self.second)
        return self.first / (np.sqrt(self.maximum) + epsilon)

    def advance(
        self, point: FloatArray, gradient: FloatArray, rate: float, bounds: Bounds
    ) -> FloatArray:
        """Apply one update and project the trial onto the box."""
        self.step += 1
        rule = self.options.update
        if rule == "sgd":
            displacement = self._sgd(gradient, rate)
        elif rule in ("momentum", "nesterov"):
            displacement = self._momentum(gradient, rate)
        elif rule == "adagrad":
            displacement = -rate * self._adagrad(gradient)
        elif rule == "rmsprop":
            displacement = -rate * self._rmsprop(gradient)
        else:
            # Multiply numerator and denominator by sqrt(1 - beta2**t) to
            # apply both bias corrections without dividing the second moment.
            root = math.sqrt(1 - self.options.beta2**self.step)
            epsilon = root * self.options.epsilon
            direction = (
                self._adam(gradient, epsilon)
                if rule == "adam"
                else self._amsgrad(gradient, epsilon)
            )
            displacement = -rate * (direction * (root / (1 - self.options.beta1**self.step)))
        trial = np.clip(point + displacement, bounds.lower, bounds.upper)
        if rule in ("momentum", "nesterov"):
            self.first = trial - point
        return trial


def stochastic_gradient(
    problem: StochasticProblem, *, options: StochasticGradientOptions | None = None
) -> StochasticGradientResult:
    """Minimize a finite mean loss with shuffled mini-batches and box projection.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : StochasticProblem
        Each callback receives repeated design rows and their sample indices.
        It returns one loss or gradient per row.
    options : StochasticGradientOptions | None, default=None
        None uses :class:`StochasticGradientOptions` defaults.

    Returns
    -------
    StochasticGradientResult
        Last design, completed epochs, sample counts and final evidence.

    Raises
    ------
    TypeError, ValueError
        A callback returns invalid loss or gradient rows.
    """
    started = perf_counter()
    options = StochasticGradientOptions() if options is None else options
    evaluator = _StochasticEvaluator(problem, options.max_evaluations)
    bounds = evaluator.bounds
    point = problem.initial_design
    initial_value = value = math.nan
    norm = None
    completed = 0
    history: list[StochasticGradientIteration] = []
    generator = np.random.default_rng(options.rng)
    initial_rng_state = None
    updates = _Updates(point, options)

    try:
        scale = evaluator.initial_stationarity_scale() if options.final_stationarity_check else None
        for epoch in range(1, options.max_iterations + 1):
            if epoch == 1:
                initial_rng_state = copy.deepcopy(generator.bit_generator.state)
            order = generator.permutation(problem.n_samples)
            rate = _learning_rate(options, epoch)
            losses = np.empty(problem.n_samples)
            for start in range(0, problem.n_samples, options.batch_size):
                batch = order[start : start + options.batch_size]
                sample_point = point
                if options.update == "nesterov":
                    with _checked_update():
                        sample_point = updates._nesterov(point, bounds)
                loss = evaluator.objective(sample_point, batch)
                losses[start : start + batch.size] = loss
                if batch.size == problem.n_samples:
                    if updates.step == 0:
                        initial_value = loss
                    if np.array_equal(sample_point, point):
                        value = loss
                gradient = evaluator.gradient(sample_point, batch)
                with _checked_update():
                    point = updates.advance(point, gradient, rate, bounds)
                value = math.nan

            completed = epoch
            # A denied diagnostic cannot undo the last update or skip its callback.
            denied = None
            if options.record_full_objective:
                try:
                    value = evaluator.objective(point)
                except EvaluationBudgetExceededError as error:
                    denied = str(error)
            history.append(
                StochasticGradientIteration(
                    iteration=epoch,
                    point=point,
                    objective_value=value,
                    mean_batch_loss=_mean(losses),
                    gradient_norm=float(np.linalg.norm(gradient, ord=np.inf)),
                    learning_rate=rate,
                    counts=evaluator.counts(),
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status = OptimizationStatus.STOPPED
                message = "The stop callback ended training."
                break
            if denied is not None:
                status = OptimizationStatus.MAX_EVALUATIONS
                message = denied
                break
        else:
            if math.isnan(value):
                value = evaluator.objective(point)
            if completed == 0:
                initial_value = value
            if scale is None:
                status = OptimizationStatus.MAX_ITERATIONS
                message = "Training reached the epoch limit without a stationarity check."
            else:
                status, norm = evaluator.qualify(point, scale, options.gradient_tolerance)
                if status is OptimizationStatus.CONVERGED:
                    message = "The projected full gradient meets the stationarity tolerance."
                elif status is OptimizationStatus.STALLED:
                    message = "The projected full gradient exceeds the stationarity tolerance."
                else:
                    message = "The full-gradient stationarity test is nonfinite."
    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = str(error)
    except _NonfiniteUpdateError:
        status = OptimizationStatus.NUMERICAL_ERROR
        message = "The stochastic update produced nonfinite arithmetic."

    counts = evaluator.counts()
    observed = counts.objective > 0 or bool(counts.gradient)
    return StochasticGradientResult(
        problem=OptimizationProblem(
            _FullObjective(replace(problem, evaluation_budget=None)),
            problem.initial_design,
            bounds,
        ),
        stochastic_problem=problem,
        projected_gradient_norm=norm,
        initial_point=problem.initial_design,
        initial_objective_value=initial_value,
        point=point,
        objective_value=value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed,
        counts=counts,
        history=tuple(history),
        elapsed_seconds=perf_counter() - started,
        initial_rng_state=initial_rng_state,
        feasible=True if observed else None,
        constraint_violation=0.0 if observed else None,
        evaluation_options=EvaluationOptions(),
    )
