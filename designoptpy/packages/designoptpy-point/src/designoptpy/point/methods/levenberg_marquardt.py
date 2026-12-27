# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bounded Levenberg-Marquardt minimization of a residual cost.

For a robust cost, the residual vector r and its Jacobian J below include the row weights
from :mod:`designoptpy.point.least_squares`. The weights stay fixed within the model.
Levenberg-Marquardt adds a damping term to the Gauss-Newton model: the step solves
``(J.T J + damping I) p = -J.T r``. The damping penalizes the squared step length, a form of
regularization. Large damping gives short steps close to gradient descent; small damping
approaches Gauss-Newton. The damping is isotropic: it adds the same curvature in every
coordinate, so choose variable units of similar scale.

The solver solves the equivalent augmented least-squares model
``[J; sqrt(damping) I] p ≈ [-r; 0]``. This avoids the normal equations, whose product
``J.T J`` squares the condition number, and it supports a rank-deficient Jacobian.

Each trial compares the actual cost reduction with the reduction predicted by the undamped
linear model. The agreement ratio decides two things. A trial is accepted only when the cost
decreases and the ratio exceeds a threshold. Poor agreement increases the damping, and good
agreement decreases it. A rejected trial keeps the design and its linearization, so the next
trial needs no new Jacobian.

Spectral steps. The singular value decomposition ``J_F = U diag(s) V.T`` of the free Jacobian
gives each damped step in closed form, ``p_F = V diag(s / (s**2 + damping)) U.T (-r)``. This is
the minimizer of the same augmented model, because ``[J_F; sqrt(damping) I]`` has the right
singular vectors V and the singular values ``sqrt(s**2 + damping)``. The filter factors
``s / (s**2 + damping)`` show the two limits: ``1 / s`` (Gauss-Newton) for small damping and
``s / damping`` (gradient descent) for large damping. One decomposition then serves every trial
of a linearization.

Bounds. A coordinate whose descent an active bound blocks keeps ``p_i = 0``, and the damped
model is solved on the free columns ``J_F``. The trial removes outward components at active
bounds and shortens the step along its ray to the first bound. Coordinates that reach a bound
within rounding are placed on it. Removing an outward component cannot remove descent, because
each removed term ``g_i * p_i`` is at least 0. The predicted reduction uses the evaluated step
``trial_point - x``. The undamped model decreases from ``t = 0`` to ``t = 1`` along the damped
step, so the prediction stays positive along the shortened ray.

The stationarity test is that of the other gradient methods
(:mod:`designoptpy.point.methods`), applied to ``g = J.T @ r``;
:class:`~designoptpy.point.least_squares.LeastSquaresOptions` states it and the step-size stop
rule. The solver has its own residual evaluator, which counts the work and enforces
``LeastSquaresProblem.evaluation_budget``.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point.least_squares import LeastSquaresProblem
>>> problem = LeastSquaresProblem(
...     residual=lambda points: points - 3.0,
...     initial_design=np.array([0.0]),
... )
>>> result = levenberg_marquardt(problem)
>>> np.allclose(result.point, [3.0], atol=1e-6)
True
>>> result.history[0].predicted_reduction > 0.0
True
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.point.least_squares import (
    LeastSquaresOptions,
    LeastSquaresProblem,
    LeastSquaresResult,
    _LeastSquaresEvaluator,
)
from designoptpy.point.methods._gradient import (
    _bounded_step_point,
    _budget_message,
    _projected_gradient,
)
from designoptpy.point.problem import _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    GradientIteration,
    OptimizationStatus,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class LevenbergMarquardtOptions(LeastSquaresOptions):
    """Options of :func:`levenberg_marquardt`: the damping and the inherited least-squares fields.

    :class:`~designoptpy.point.least_squares.LeastSquaresOptions` documents the inherited
    fields.

    Attributes
    ----------
    initial_damping : float, default=1e-3
        Damping of the first trial, positive and finite, with
        ``minimum_damping <= initial_damping <= maximum_damping``.
    minimum_damping : float, default=1e-15
        Lower limit of the damping, positive and finite.
    maximum_damping : float, default=1e15
        Upper limit of the damping, positive and finite. A trial rejected at this damping stops
        the run with NO_FEASIBLE_STEP.
    damping_increase : float, default=4.0
        Factor of the damping after an agreement ratio below 0.25, finite and above 1. The
        result is limited to ``maximum_damping``.
    damping_decrease : float, default=0.5
        Factor of the damping after an agreement ratio above 0.75, in (0, 1). The result is
        limited to ``minimum_damping``.
    acceptance_threshold : float, default=1e-4
        A trial with a cost decrease is accepted when its agreement ratio exceeds this value,
        in [0, 0.25).
    spectral_steps : bool, default=False
        False solves the augmented model with ``lstsq`` for every trial. True decomposes the
        free Jacobian once per linearization and forms each step with the filter factors (see
        the module docstring), so a trial after a rejection costs only matrix-vector products.
        Tradeoff: the step is the same in exact arithmetic, but its rounding differs. A
        borderline acceptance or damping update can change, and at extreme scales or with
        nearly dependent columns the results can differ beyond rounding.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain.
    """

    initial_damping: float = 1e-3
    minimum_damping: float = 1e-15
    maximum_damping: float = 1e15
    damping_increase: float = 4.0
    damping_decrease: float = 0.5
    acceptance_threshold: float = 1e-4
    spectral_steps: bool = False

    def __post_init__(self) -> None:
        """Validate the fields; the class docstrings state their domains."""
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
        if not isinstance(self.spectral_steps, bool):
            raise TypeError("spectral_steps must be a boolean.")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LevenbergMarquardtIteration(GradientIteration):
    """One damped residual trial, its cost-model agreement, and the retained design.

    ``residuals``, ``jacobian``, and ``gradient`` belong to ``starting_point``.
    ``search_direction`` is the evaluated trial step ``trial_point - starting_point``, after the
    bound projection and the shortening to the box. ``step_size`` is 1 on acceptance and 0 on
    rejection; a rejected ``point`` equals its start. The inherited ``gradient_record`` stays
    None. The cost gradient includes the loss weights.

    Attributes
    ----------
    residuals : FloatArray
        Raw residual vector at ``starting_point``, shape (n_residuals,).
    jacobian : FloatArray
        Raw Jacobian at ``starting_point``, shape (n_residuals, n_variables). Shape (0, 0) when
        ``retain_derivatives`` is False.
    trial_point, trial_objective : FloatArray, float
        Evaluated trial design and its cost, also after a rejection.
    damping, next_damping : float
        Damping of this trial, and the damping after the agreement test.
    predicted_reduction : float
        Cost reduction of the undamped weighted model along the evaluated trial step.
    actual_reduction : float
        Cost reduction at ``trial_point``.
    agreement_ratio : float
        ``actual_reduction / predicted_reduction``; ``-inf`` when the model predicts no positive
        reduction.
    step_accepted : bool
        True when the trial became the retained design.
    jacobian_record : DerivativeResult | None
        Finite-difference record of a Jacobian that this trial computed, with
        ``retain_derivative_records=True``; its ``values[0]`` equals ``jacobian``. None
        otherwise, for an analytic Jacobian, and in a trial that follows a rejected one, which
        reuses the Jacobian of the unchanged design.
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
    jacobian_record: DerivativeResult | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LevenbergMarquardtResult(LeastSquaresResult):
    """Result of :func:`levenberg_marquardt` with the damping of its next trial.

    Attributes
    ----------
    final_damping : float
        Damping of the next trial: ``initial_damping`` when no trial completed, else
        ``next_damping`` of the last completed trial, also after STOPPED. A trial rejected at
        ``maximum_damping`` has ``next_damping == maximum_damping``. A budget denial or a
        numerical stop inside a trial keeps the damping of that trial. Independent of history
        retention.
    """

    final_damping: float


def levenberg_marquardt(
    problem: LeastSquaresProblem, *, options: LevenbergMarquardtOptions | None = None
) -> LevenbergMarquardtResult:
    """Minimize the selected residual cost with adaptive Levenberg-Marquardt damping.

    The module docstring explains the method and its limits. Status meanings are on
    :class:`~designoptpy.point.OptimizationStatus`. Without a stop, the run ends with
    MAX_ITERATIONS after the last permitted trial and evaluates no further Jacobian; a small
    last step still gets its stationarity pass.

    Parameters
    ----------
    problem : LeastSquaresProblem
        Residual model with one initial design, optional analytic Jacobian, optional bounds
        (outward infinite limits allowed), and optional residual row budget.
    options : LevenbergMarquardtOptions | None
        Solver controls; None uses the defaults.

    Returns
    -------
    LevenbergMarquardtResult
        Final design and residuals, cost, status, counts, wall-clock ``elapsed_seconds`` of the
        solver loop, ``final_damping``, and the retained :class:`LevenbergMarquardtIteration`
        records, accepted and rejected. The status is CONVERGED (the only success), STALLED,
        NO_FEASIBLE_STEP (a trial rejected at ``maximum_damping``), MAX_ITERATIONS,
        MAX_EVALUATIONS, STOPPED, or NUMERICAL_ERROR (an overflowed gradient or a step that is
        not finite).

    Raises
    ------
    TypeError
        ``problem`` is not a LeastSquaresProblem, or ``options`` is not
        LevenbergMarquardtOptions.
    ValueError
        A residual or Jacobian output violates its contract, the cost overflows, or
        a robust row multiplier underflows to zero.
    """
    if not isinstance(problem, LeastSquaresProblem):
        raise TypeError("levenberg_marquardt requires LeastSquaresProblem.")
    started = perf_counter()
    options = LevenbergMarquardtOptions() if options is None else options
    if not isinstance(options, LevenbergMarquardtOptions):
        raise TypeError("options must be LevenbergMarquardtOptions.")
    evaluator = _LeastSquaresEvaluator(problem, options)
    bounds = problem.design_bounds
    movable = bounds.lower < bounds.upper
    current = problem.initial_design.copy()
    residuals: FloatArray | None = None
    current_value = initial_value = float("nan")
    history: list[LevenbergMarquardtIteration] = []
    damping = options.initial_damping
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    completed_iterations = 0
    linearization: tuple[FloatArray, FloatArray, FloatArray] | None = None
    # Singular values, right singular vectors, and U.T @ (-r) of the free Jacobian of the
    # current linearization, used by the spectral steps.
    factorization: tuple[FloatArray, FloatArray, FloatArray] | None = None
    gradient = np.zeros(current.size)
    blocked = np.zeros(current.size, dtype=bool)
    gradient_norm = np.inf
    # Projected-gradient norm at the current design; None after a move without a new gradient.
    final_norm: float | None = None
    stationarity_scale: float | None = None
    stagnant = False
    try:
        residuals = evaluator.residual(current)
        current_value = initial_value = evaluator.cost(residuals)
        iteration = 1
        # After a small trial step, one more pass tests stationarity at the resulting design.
        while iteration <= options.max_iterations or stagnant:
            # Linearize at a new design. A rejected trial keeps the design and its linearization,
            # so its record holds no Jacobian record.
            jacobian_record: DerivativeResult | None = None
            if linearization is None:
                jacobian, jacobian_record = evaluator.jacobian(
                    current, residuals, retain_record=options.retain_derivative_records
                )
                model_residuals, model_jacobian = evaluator.weighted_model(residuals, jacobian)
                linearization = jacobian, model_residuals, model_jacobian
                with np.errstate(over="ignore", invalid="ignore"):
                    gradient = model_jacobian.T @ model_residuals
                if not np.all(np.isfinite(gradient)):
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "The residual gradient overflowed; rescale the residual model."
                    break
                projected_gradient, blocked = _projected_gradient(gradient, current, bounds)
                gradient_norm = float(np.linalg.norm(projected_gradient, ord=np.inf))
                final_norm = gradient_norm
                if stationarity_scale is None:
                    stationarity_scale = max(1.0, gradient_norm)
            jacobian, model_residuals, model_jacobian = linearization
            assert stationarity_scale is not None
            # Converge at first-order stationarity: a small projected gradient.
            if gradient_norm <= options.gradient_tolerance * stationarity_scale:
                status = OptimizationStatus.CONVERGED
                message = "Projected residual gradient is within tolerance."
                break
            if stagnant:
                status = OptimizationStatus.STALLED
                message = "Step stagnated with a nonstationary projected residual gradient."
                break
            # Damped step on the free coordinates: [J_F; sqrt(damping) I] p_F ≈ [-r; 0].
            # The added identity rows penalize step length without forming J.T @ J.
            free = ~blocked & movable
            free_count = int(np.count_nonzero(free))
            step = np.zeros_like(current)
            if options.spectral_steps:
                # The free set belongs to the linearization, so one decomposition serves every
                # trial until a step is accepted.
                if factorization is None:
                    left, singular, right_t = np.linalg.svd(
                        model_jacobian[:, free], full_matrices=False
                    )
                    factorization = (singular, right_t, left.T @ (-model_residuals))
                step[free] = _spectral_step(*factorization, damping, jacobian.shape[0])
            else:
                augmented_jacobian = np.vstack(
                    (model_jacobian[:, free], np.sqrt(damping) * np.eye(free_count))
                )
                augmented_target = np.concatenate((-model_residuals, np.zeros(free_count)))
                step[free] = np.linalg.lstsq(augmented_jacobian, augmented_target, rcond=None)[0]
            if not np.all(np.isfinite(step)):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The damped residual model produced a nonfinite step."
                break
            # Keep the trial inside the box: remove outward components at active bounds,
            # shorten the step along its ray to the first bound, and place coordinates that
            # reach a bound within rounding on it.
            outward = ((current <= bounds.lower) & (step < 0.0)) | (
                (current >= bounds.upper) & (step > 0.0)
            )
            step[outward] = 0.0
            fraction = min(1.0, float(bounds.maximum_step(current, step)[0]))
            trial_point = _bounded_step_point(current, fraction, step, bounds)
            trial_step = trial_point - current
            trial_residuals = evaluator.residual(trial_point)
            trial_value = evaluator.cost(trial_residuals)
            # Compare the actual reduction with the reduction of the undamped linear model.
            linear_residual_change = model_jacobian @ trial_step
            predicted_reduction = -float(gradient @ trial_step) - 0.5 * float(
                linear_residual_change @ linear_residual_change
            )
            actual_reduction = current_value - trial_value
            agreement = (
                actual_reduction / predicted_reduction if predicted_reduction > 0.0 else -np.inf
            )
            accepted = actual_reduction > 0.0 and agreement > options.acceptance_threshold
            # Poor agreement increases the damping; good agreement decreases it.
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
                    jacobian=jacobian if options.retain_derivatives else np.empty((0, 0)),
                    gradient=gradient if options.retain_derivatives else np.empty(0),
                    search_direction=trial_step if options.retain_derivatives else np.empty(0),
                    step_size=1.0 if accepted else 0.0,
                    trial_point=trial_point,
                    trial_objective=trial_value,
                    damping=damping,
                    next_damping=next_damping,
                    predicted_reduction=predicted_reduction,
                    actual_reduction=actual_reduction,
                    agreement_ratio=float(agreement),
                    step_accepted=accepted,
                    jacobian_record=jacobian_record,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            completed_iterations = iteration
            small_step = np.linalg.norm(trial_step) <= options.step_tolerance * (
                1.0 + np.linalg.norm(current)
            )
            current, current_value = endpoint, endpoint_value
            if accepted:
                # The new design needs a new linearization and stationarity test.
                residuals = trial_residuals
                linearization = None
                factorization = None
                final_norm = None
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                # The completed trial fixed the damping of the next trial; report that one.
                damping = next_damping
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
    except EvaluationBudgetExceededError as error:
        # A budget stop is a normal termination at the last accepted design.
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)
    inliers, outliers = evaluator.residual_counts(residuals)
    return LevenbergMarquardtResult(
        problem=problem.to_optimization_problem(loss=options.loss, loss_scale=options.loss_scale),
        least_squares_problem=problem,
        point=current,
        final_residuals=residuals,
        inlier_count=inliers,
        outlier_count=outliers,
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
        gradient_norm=final_norm,
        final_damping=damping,
    )


def _spectral_step(
    singular: FloatArray,
    right_vectors: FloatArray,
    projected_target: FloatArray,
    damping: float,
    row_count: int,
) -> FloatArray:
    """Return the spectral damped step on the free coordinates (see the module docstring).

    The singular values of the augmented matrix ``[J_F; sqrt(damping) I]`` are
    ``t = hypot(s, sqrt(damping))``, so each filter factor is ``(s / t) / t``: two divisions
    with quotients at most one in size, without a square that can overflow or underflow. A
    component whose ``t`` is at most ``eps * (row_count + n_free) * max(t)`` is set to zero, as
    ``numpy.linalg.lstsq`` with ``rcond=None`` does for the augmented matrix.

    Parameters
    ----------
    singular : FloatArray
        Singular values s of the free Jacobian, shape (k,), with k = min(row_count, n_free).
    right_vectors : FloatArray
        Right singular vectors V.T, shape (k, n_free).
    projected_target : FloatArray
        ``U.T @ (-r)``, shape (k,).
    damping : float
        Positive finite damping.
    row_count : int
        Number of residuals, the row count of J_F.

    Returns
    -------
    FloatArray
        Step on the free coordinates, shape (n_free,).
    """
    augmented = np.hypot(singular, np.sqrt(damping))
    free_count = right_vectors.shape[1]
    cutoff = np.finfo(np.float64).eps * (row_count + free_count) * np.max(augmented, initial=0.0)
    filters = np.zeros_like(singular)
    kept = augmented > cutoff
    filters[kept] = (singular[kept] / augmented[kept]) / augmented[kept]
    return np.asarray(right_vectors.T @ (filters * projected_target), dtype=np.float64)
