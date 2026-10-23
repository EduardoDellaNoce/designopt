"""Minimize unconstrained residuals with adaptive Levenberg-Marquardt damping.

Accept one initial point and a residual model with optional analytic Jacobian. Return the accepted
design, residual vector, half-squared cost, counts, and model-agreement records. Accept a trial only
when its true cost decreases and its agreement ratio exceeds the configured threshold. If a trial is
rejected, retain the current point and its residual linearization. Before every trial, test
``||J.T @ r||_inf <= gradient_tolerance * max(1, ||J.T @ r0||_inf)``, with ``r0`` the initial
residuals. A small trial step requests one more pass, which tests the resulting design:
``CONVERGED`` when the test passes, ``STALLED`` otherwise. A trial rejected at
``maximum_damping`` reports ``NO_FEASIBLE_STEP``.

The model ``r(x+p) ≈ r + Jp`` gives ``(J.T@J + damping*I)p = -J.T@r``. Solve the equivalent
augmented least-squares model ``[J; sqrt(damping)*I] p ≈ [-r; 0]``. This calculation avoids forming
the normal equations and supports rank-deficient Jacobians. Large damping gives shorter steps close
to gradient descent; small damping approaches Gauss-Newton. Compare actual cost reduction with
reduction predicted by the undamped residual model. Poor agreement increases damping, and good
agreement decreases it. Isotropic damping applies one scale to all coordinates, so callers must
choose suitable variable units.

Rank deficiency means fewer independent rows or columns than the smaller matrix dimension.
Normal equations multiply by J.T and can worsen numerical conditioning. Ill-conditioning means
small input errors can cause large solution changes.
Isotropic damping uses the same added curvature in every coordinate.

This solver has no design bounds and no ``evaluation_budget``: a
LeastSquaresProblem holds neither, and no accounting boundary wraps the solver.
Its own evaluator counts the residual and Jacobian work; ``max_iterations`` limits the attempts.
The result's ``elapsed_seconds`` is the wall-clock time of this solver loop.

Examples
--------
>>> import numpy as np
>>> from designopt.point.least_squares import LeastSquaresProblem
>>> problem = LeastSquaresProblem(
...     residual=lambda points: points - 3.0,
...     initial_design=np.array([0.0]),
... )
>>> result = levenberg_marquardt(problem)
>>> np.allclose(result.point, [3.0], atol=1e-6)
True
>>> result.history[0].predicted_reduction > 0.0
True

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from designopt.core.arrays import FloatArray
from designopt.point.least_squares import (
    LeastSquaresOptions,
    LeastSquaresProblem,
    LeastSquaresResult,
    _LeastSquaresEvaluator,
    _residual_cost,
)
from designopt.point.problem import _normalize_real_fields
from designopt.point.results import GradientIteration, OptimizationStatus, _retain_history


@dataclass(frozen=True, slots=True, eq=False)
class LevenbergMarquardtOptions(LeastSquaresOptions):
    """Configure Levenberg-Marquardt damping and inherited least-squares controls.

    Default initial_damping=1e-3 lies between minimum_damping=1e-15 and maximum_damping=1e15.
    Require all three damping values positive and finite. If the agreement ratio is below 0.25,
    multiply damping by damping_increase, default 4. If the ratio is above 0.75, multiply damping by
    damping_decrease, default 0.5. Clamp damping to the configured limits. acceptance_threshold
    defaults to 1e-4 and must lie in [0, 0.25). Rejected attempts at maximum damping stop without
    success. LeastSquaresOptions supplies iteration, gradient, step, numerical Jacobian, and
    retention controls.

    Damping penalizes squared step length in the residual linearization.
    Larger damping restricts movement when the local model predicts the true cost poorly.
    """

    initial_damping: float = 1e-3
    minimum_damping: float = 1e-15
    maximum_damping: float = 1e15
    damping_increase: float = 4.0
    damping_decrease: float = 0.5
    acceptance_threshold: float = 1e-4

    def __post_init__(self) -> None:
        """Validate inherited residual controls and the adaptive damping settings.

        Require ordered positive damping limits and growth above one.
        Require contraction between zero and one.
        These ranges let rejected trials increase stabilization and well-predicted trials reduce it.

        Raises
        ------
        TypeError
            If inherited integer controls or policy objects have incompatible types.
        ValueError
            If inherited controls, damping, or agreement settings violate their declared limits.
        """
        _normalize_real_fields(self)
        LeastSquaresOptions.__post_init__(self)
        for name in ("initial_damping", "minimum_damping", "maximum_damping"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not self.minimum_damping <= self.initial_damping <= self.maximum_damping:
            raise ValueError(
                "initial_damping must lie between minimum_damping and maximum_damping."
            )
        if not np.isfinite(self.damping_increase) or self.damping_increase <= 1.0:
            raise ValueError("damping_increase must be finite and greater than one.")
        if not 0.0 < self.damping_decrease < 1.0:
            raise ValueError("damping_decrease must lie strictly between zero and one.")
        if not 0.0 <= self.acceptance_threshold < 0.25:
            raise ValueError("acceptance_threshold must lie in [0, 0.25).")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LevenbergMarquardtIteration(GradientIteration):
    """Record one damped residual trial and its cost-model agreement.

    residuals, jacobian, and gradient belong to starting_point. search_direction reaches
    trial_point, while point stores the accepted endpoint. step_size is one on acceptance and zero
    on rejection; a rejected point equals its start. damping generated the trial, and next_damping
    is the updated control. predicted_reduction uses the undamped residual model. actual_reduction
    and agreement_ratio use the true trial cost, including rejected trials.
    """

    residuals: FloatArray
    jacobian: FloatArray
    trial_point: FloatArray
    trial_objective: float
    damping: float
    next_damping: float
    predicted_reduction: float
    actual_reduction: float
    agreement_ratio: float
    step_accepted: bool


def levenberg_marquardt(
    problem: LeastSquaresProblem, *, options: LevenbergMarquardtOptions | None = None
) -> LeastSquaresResult:
    """Minimize half the squared residual norm with adaptive Levenberg-Marquardt damping.

    Use the supplied options or their defaults and the problem's analytic or numerical residual
    Jacobian. Solve an augmented least-squares model to penalize long steps without forming normal
    equations. Accept only a decreasing trial with sufficient actual-to-predicted agreement. Return
    the retained endpoint, residuals, counts, and accepted/rejected model records. A sufficiently
    small residual gradient is required for convergence.

    Each pass tests ``||J.T @ r||_inf <= gradient_tolerance * max(1, ||J.T @ r0||_inf)`` before
    its trial. Only an accepted trial needs a new Jacobian. A small trial step
    (``step_tolerance``) requests one more pass, also after the last permitted trial, so the test
    runs at the resulting design; a failed test reports ``STALLED``. A trial rejected at
    ``maximum_damping`` reports ``NO_FEASIBLE_STEP``. Without these stops the run ends with
    ``MAX_ITERATIONS`` after the last permitted trial and evaluates no further Jacobian.

    Damping adds a penalty on squared step length to the linear residual model. This stabilization
    by an added penalty is regularization.
    The added identity rows produce that penalty without multiplying J.T by J.
    Larger damping therefore restricts movement more strongly.

    Parameters
    ----------
    problem : LeastSquaresProblem
        Explicit residual model and optional analytic Jacobian.
    options : LevenbergMarquardtOptions | None
        Residual-gradient convergence, numerical differentiation, damping, and history controls.

    The solver has no design bounds and no ``evaluation_budget``; ``max_iterations`` limits
    its work.

    Returns
    -------
    LeastSquaresResult
        Residual vector and half-squared cost, callback counts, elapsed time, and read-only
        model-agreement records for all retained accepted or rejected attempts.
    """
    if not isinstance(problem, LeastSquaresProblem):
        raise TypeError("levenberg_marquardt requires LeastSquaresProblem.")
    started = perf_counter()
    options = LevenbergMarquardtOptions() if options is None else options
    if not isinstance(options, LevenbergMarquardtOptions):
        raise TypeError("options must be LevenbergMarquardtOptions.")
    evaluator = _LeastSquaresEvaluator(problem, options.jacobian_step)
    current = problem.initial_design.copy()
    residuals = evaluator.residual(current)
    current_value = initial_value = _residual_cost(residuals)
    history: list[LevenbergMarquardtIteration] = []
    damping = options.initial_damping
    identity = np.eye(current.size)
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    completed_iterations = 0
    linearized_jacobian: FloatArray | None = None
    gradient = np.zeros(current.size)
    gradient_norm = np.inf
    stationarity_scale: float | None = None
    stagnant = False
    iteration = 1
    # After a small trial step, one more pass tests stationarity at the resulting design.
    while iteration <= options.max_iterations or stagnant:
        # Linearize at a new design. A rejected trial keeps the design and its linearization.
        if linearized_jacobian is None:
            linearized_jacobian = evaluator.jacobian(current)
            with np.errstate(over="ignore", invalid="ignore"):
                gradient = linearized_jacobian.T @ residuals
            if not np.all(np.isfinite(gradient)):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The residual gradient overflowed; rescale the residual model."
                break
            gradient_norm = float(np.linalg.norm(gradient, ord=np.inf))
            if stationarity_scale is None:
                stationarity_scale = max(1.0, gradient_norm)
        jacobian = linearized_jacobian
        assert stationarity_scale is not None
        # Converge at first-order stationarity, relative to the initial gradient.
        if gradient_norm <= options.gradient_tolerance * stationarity_scale:
            status = OptimizationStatus.CONVERGED
            message = "Residual gradient is within tolerance."
            break
        if stagnant:
            status = OptimizationStatus.STALLED
            message = "Step stagnated with a nonstationary residual gradient."
            break
        # The added identity rows penalize step length without forming J.T @ J.
        augmented_jacobian = np.vstack((jacobian, np.sqrt(damping) * identity))
        augmented_target = np.concatenate((-residuals, np.zeros(current.size)))
        step = np.linalg.lstsq(augmented_jacobian, augmented_target, rcond=None)[0]
        if not np.all(np.isfinite(step)):
            status = OptimizationStatus.NUMERICAL_ERROR
            message = "The damped residual model produced a nonfinite step."
            break
        trial_point = current + step
        trial_residuals = evaluator.residual(trial_point)
        trial_value = _residual_cost(trial_residuals)
        linear_residual_change = jacobian @ step
        predicted_reduction = -float(gradient @ step) - 0.5 * float(
            linear_residual_change @ linear_residual_change
        )
        actual_reduction = current_value - trial_value
        agreement = actual_reduction / predicted_reduction if predicted_reduction > 0.0 else -np.inf
        accepted = actual_reduction > 0.0 and agreement > options.acceptance_threshold
        next_damping = damping
        if agreement < 0.25:
            next_damping = min(options.maximum_damping, damping * options.damping_increase)
        elif agreement > 0.75:
            next_damping = max(options.minimum_damping, damping * options.damping_decrease)
        endpoint = trial_point if accepted else current
        endpoint_value = trial_value if accepted else current_value
        history.append(
            LevenbergMarquardtIteration(
                iteration=iteration,
                point=endpoint,
                objective_value=endpoint_value,
                starting_point=current,
                residuals=residuals,
                jacobian=jacobian,
                gradient=gradient,
                search_direction=step,
                step_size=1.0 if accepted else 0.0,
                trial_point=trial_point,
                trial_objective=trial_value,
                damping=damping,
                next_damping=next_damping,
                predicted_reduction=predicted_reduction,
                actual_reduction=actual_reduction,
                agreement_ratio=float(agreement),
                step_accepted=accepted,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        completed_iterations = iteration
        small_step = np.linalg.norm(step) <= options.step_tolerance * (
            1.0 + np.linalg.norm(current)
        )
        current, current_value = endpoint, endpoint_value
        if accepted:
            # The new design needs a new linearization and stationarity test.
            residuals = trial_residuals
            linearized_jacobian = None
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status, message = OptimizationStatus.STOPPED, "Stopped by callback."
            break
        # A small step detects lost progress; the next pass decides convergence.
        if small_step:
            stagnant = True
        elif not accepted and damping == options.maximum_damping:
            status = OptimizationStatus.NO_FEASIBLE_STEP
            message = "Damping reached its maximum without an acceptable trial."
            break
        damping = next_damping
        iteration += 1
    return LeastSquaresResult(
        problem=problem.to_optimization_problem(),
        least_squares_problem=problem,
        point=current,
        final_residuals=residuals,
        objective_value=current_value,
        initial_point=problem.initial_design,
        initial_objective_value=initial_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed_iterations,
        counts=evaluator.counts(),
        history=tuple(history),
        elapsed_seconds=perf_counter() - started,
    )
