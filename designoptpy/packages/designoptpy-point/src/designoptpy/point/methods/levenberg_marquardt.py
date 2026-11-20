# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Minimize bounded residuals with adaptive Levenberg-Marquardt damping.

The method accepts one initial point and a residual model with optional analytic Jacobian,
optional design bounds, and an optional residual row budget. It returns the accepted design,
residual vector, half-squared cost, counts, and model-agreement records. It accepts a trial only
when its true cost decreases and its agreement ratio exceeds the configured threshold. If a trial
is rejected, the method retains the current point and its residual linearization. Before every
trial, it tests ``||pg||_inf <= gradient_tolerance * max(1, ||pg0||_inf)``. Here ``pg`` is the
projected gradient (``J.T @ r`` with each component zero whose descent an active bound blocks)
and ``pg0`` its value at the initial design. A small trial step requests one more pass, which
tests the resulting design: ``CONVERGED`` when the test passes, ``STALLED`` otherwise. A trial
rejected at ``maximum_damping`` reports ``NO_FEASIBLE_STEP``.

The model ``r(x+p) ≈ r + Jp`` gives ``(J.T@J + damping*I)p = -J.T@r``. The method solves the
equivalent augmented least-squares model ``[J; sqrt(damping)*I] p ≈ [-r; 0]``. This calculation
avoids forming the normal equations and supports rank-deficient Jacobians. Large damping gives
shorter steps close to gradient descent; small damping approaches Gauss-Newton. The method
compares the actual cost reduction with the reduction predicted by the undamped residual model.
Poor agreement increases damping, and good agreement decreases it. Isotropic damping applies one
scale to all coordinates, so callers must choose suitable variable units.

With ``spectral_steps`` the method factors the free Jacobian once per linearization,
``J_F = U diag(s) V.T``, and forms each damped step in closed form,
``p_F = V diag(s / (s**2 + damping)) U.T (-r)``. This is the minimizer of the same augmented
model, because ``[J_F; sqrt(damping) I]`` has the right singular vectors V and the singular
values ``sqrt(s**2 + damping)``. The factors ``s / (s**2 + damping)`` are filter factors: they
show the limits toward Gauss-Newton (``1 / s`` for small damping) and gradient descent
(``s / damping`` for large damping). A trial after a rejection then needs only matrix-vector
products, not a new decomposition.

Rank deficiency means fewer independent rows or columns than the smaller matrix dimension.
Normal equations multiply by J.T and can worsen numerical conditioning. Ill-conditioning means
small input errors can cause large solution changes.
Isotropic damping uses the same added curvature in every coordinate.

Bounds: coordinates whose descent an active bound blocks keep ``p_i = 0``, and the damped model is
solved on the free columns ``J_F``. The trial then removes outward components at active bounds and
shortens the step along its ray to the first bound that it reaches, ``min(1, maximum_step)``.
Coordinates that reach a bound within rounding are placed on it. The predicted reduction uses the
step of the trial design that was actually evaluated, ``trial_point - x``. The undamped model
decreases from ``t = 0`` to ``t = 1`` along the damped step, so the prediction stays positive along
the shortened ray. Removing an outward component cannot remove descent: each removed term
``g_i * p_i`` is nonnegative.

``LeastSquaresProblem.evaluation_budget`` caps the residual callback rows, including the
finite-difference probes; analytic Jacobian calls cost no row. A row that does not fit ends the
run with ``MAX_EVALUATIONS`` at the last accepted design; a denied initial evaluation returns the
initial design, objective NaN, and ``final_residuals=None``. No accounting boundary wraps the
solver: its own evaluator counts the residual and Jacobian work and enforces the cap.
``max_iterations`` limits the attempts. The result's ``elapsed_seconds`` is the wall-clock time of
this solver loop.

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
    _residual_cost,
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
    """Configure Levenberg-Marquardt damping and inherited least-squares controls.

    The default initial_damping=1e-3 lies between minimum_damping=1e-15 and
    maximum_damping=1e15. All three damping values must be positive and finite. If the agreement
    ratio is below 0.25, the method multiplies damping by damping_increase, default 4. If the
    ratio is above 0.75, it multiplies damping by damping_decrease, default 0.5. It clamps
    damping to the configured limits. acceptance_threshold defaults to 1e-4 and must lie in
    [0, 0.25). Rejected attempts at maximum damping stop without success. LeastSquaresOptions
    supplies iteration, gradient, step, numerical Jacobian, and retention controls.

    Damping penalizes squared step length in the residual linearization.
    Larger damping restricts movement when the local model predicts the true cost poorly.

    ``spectral_steps`` (default False) selects how a damped step is solved. False solves the
    augmented least-squares model ``[J_F; sqrt(damping) I] p ≈ [-r; 0]`` with ``lstsq`` for every
    trial. True decomposes the free Jacobian once per linearization and forms each trial step
    with the filter factors ``s / (s**2 + damping)``, so a trial after a rejection costs
    matrix-vector products instead of a new decomposition. The filters use
    ``(s / t) / t`` with ``t = hypot(s, sqrt(damping))``, so no square of a singular value is
    formed. A component is zero when ``t <= eps * (n_residuals + n_free) * max(t)``, the rank
    rule of ``lstsq`` on the augmented matrix. Tradeoff: the step is the same in exact
    arithmetic, but its rounding differs, so a borderline acceptance or damping update can
    change; at extreme scales or nearly dependent columns the results can differ beyond
    rounding.
    """

    initial_damping: float = 1e-3
    minimum_damping: float = 1e-15
    maximum_damping: float = 1e15
    damping_increase: float = 4.0
    damping_decrease: float = 0.5
    acceptance_threshold: float = 1e-4
    spectral_steps: bool = False

    def __post_init__(self) -> None:
        """Validate inherited residual controls and the adaptive damping settings.

        The method requires ordered positive damping limits and growth above one.
        It requires contraction between zero and one.
        These ranges let rejected trials increase stabilization and well-predicted trials reduce
        it.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`LevenbergMarquardtOptions`.

        Returns
        -------
        None
            The method validates and initializes this LevenbergMarquardtOptions instance in
            place. It returns no value.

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
        if not isinstance(self.spectral_steps, bool):
            raise TypeError("spectral_steps must be a boolean.")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LevenbergMarquardtIteration(GradientIteration):
    """Record one damped residual trial and its cost-model agreement.

    residuals, jacobian, and gradient belong to starting_point. search_direction is the evaluated
    trial step ``trial_point - starting_point``, after the bound projection and the shortening to
    the box; point stores the accepted endpoint. step_size is one on acceptance and zero on
    rejection; a rejected point equals its start. damping generated the trial, and next_damping
    is the updated control. predicted_reduction uses the undamped residual model along the
    evaluated trial step. actual_reduction and agreement_ratio use the true trial cost, including
    rejected trials. jacobian_record is the finite-difference record of a Jacobian that this
    iteration computed, with ``retain_derivative_records=True`` (its ``values[0]`` equals
    jacobian); it is None otherwise, for an analytic Jacobian, and after a rejected trial, which
    reuses the Jacobian of its unchanged design. The inherited gradient_record stays None,
    because the gradient is ``J.T @ r``.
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
        numerical stop inside a trial keeps the current damping, which is the ``next_damping``
        of the previous trial. Independent of history retention.

    Notes
    -----
    A separate result type keeps the damping off :class:`LeastSquaresResult`, where it would be a
    constant field for Gauss-Newton.
    """

    final_damping: float


def levenberg_marquardt(
    problem: LeastSquaresProblem, *, options: LevenbergMarquardtOptions | None = None
) -> LevenbergMarquardtResult:
    """Minimize half the squared residual norm with adaptive Levenberg-Marquardt damping.

    The method uses the supplied options or their defaults and the problem's analytic or
    numerical residual Jacobian. It solves an augmented least-squares model on the free
    coordinates to penalize long steps without forming normal equations, and keeps the trial
    inside the box. It accepts only a decreasing trial with sufficient actual-to-predicted
    agreement. It returns the retained endpoint, residuals, counts, and accepted and rejected
    model records. Convergence requires a sufficiently small projected residual gradient.

    Each pass tests ``||pg||_inf <= gradient_tolerance * max(1, ||pg0||_inf)`` before its trial,
    with ``pg`` the projected gradient of ``J.T @ r``. Only an accepted trial needs a new
    Jacobian. A small trial step (``step_tolerance``) requests one more pass, also after the last
    permitted trial, so the test runs at the resulting design; a failed test reports ``STALLED``.
    A trial rejected at ``maximum_damping`` reports ``NO_FEASIBLE_STEP``. Without these stops the
    run ends with ``MAX_ITERATIONS`` after the last permitted trial and evaluates no further
    Jacobian.

    Damping adds a penalty on squared step length to the linear residual model. This stabilization
    by an added penalty is regularization.
    The added identity rows produce that penalty without multiplying J.T by J.
    Larger damping therefore restricts movement more strongly.

    Parameters
    ----------
    problem : LeastSquaresProblem
        Explicit residual model, optional analytic Jacobian, optional ``bounds`` (outward
        infinite limits allowed), and optional ``evaluation_budget`` on the residual rows.
    options : LevenbergMarquardtOptions | None
        Residual-gradient convergence, numerical differentiation, damping, and history controls.

    Returns
    -------
    LevenbergMarquardtResult
        Residual vector and half-squared cost, callback counts, elapsed time, and read-only
        model-agreement records for all retained accepted or rejected attempts. Status
        ``CONVERGED`` (the only success), ``STALLED``, ``NO_FEASIBLE_STEP``, ``MAX_ITERATIONS``,
        ``MAX_EVALUATIONS`` (a denied residual row; the last accepted design and its residuals
        stay, and a denied initial evaluation gives objective NaN and ``final_residuals=None``),
        ``STOPPED``, or ``NUMERICAL_ERROR``. ``final_damping`` is the damping of the next trial,
        and ``gradient_norm`` the stationarity measure at ``point`` or None.

    Raises
    ------
    TypeError
        ``problem`` is not a LeastSquaresProblem, or ``options`` is not
        LevenbergMarquardtOptions.
    ValueError
        A residual or Jacobian output violates its contract, or the cost overflows.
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
    linearized_jacobian: FloatArray | None = None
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
        current_value = initial_value = _residual_cost(residuals)
        iteration = 1
        # After a small trial step, one more pass tests stationarity at the resulting design.
        while iteration <= options.max_iterations or stagnant:
            # Linearize at a new design. A rejected trial keeps the design and its linearization,
            # so its record holds no Jacobian record.
            jacobian_record: DerivativeResult | None = None
            if linearized_jacobian is None:
                linearized_jacobian, jacobian_record = evaluator.jacobian(
                    current, residuals, retain_record=options.retain_derivative_records
                )
                with np.errstate(over="ignore", invalid="ignore"):
                    gradient = linearized_jacobian.T @ residuals
                if not np.all(np.isfinite(gradient)):
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "The residual gradient overflowed; rescale the residual model."
                    break
                projected_gradient, blocked = _projected_gradient(gradient, current, bounds)
                gradient_norm = float(np.linalg.norm(projected_gradient, ord=np.inf))
                final_norm = gradient_norm
                if stationarity_scale is None:
                    stationarity_scale = max(1.0, gradient_norm)
            jacobian = linearized_jacobian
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
                    left, singular, right_t = np.linalg.svd(jacobian[:, free], full_matrices=False)
                    factorization = (singular, right_t, left.T @ (-residuals))
                step[free] = _spectral_step(*factorization, damping, jacobian.shape[0])
            else:
                augmented_jacobian = np.vstack(
                    (jacobian[:, free], np.sqrt(damping) * np.eye(free_count))
                )
                augmented_target = np.concatenate((-residuals, np.zeros(free_count)))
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
            trial_value = _residual_cost(trial_residuals)
            # Compare the actual reduction with the reduction of the undamped linear model.
            linear_residual_change = jacobian @ trial_step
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
                linearized_jacobian = None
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
    return LevenbergMarquardtResult(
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
    """Return the damped least-squares step from the singular-value decomposition of J_F.

    The step ``p = V diag(s / (s**2 + damping)) U.T (-r)`` minimizes
    ``||J_F p + r||**2 + damping ||p||**2``. The singular values of the augmented matrix
    ``[J_F; sqrt(damping) I]`` are ``t = hypot(s, sqrt(damping))``, so each filter factor is
    ``(s / t) / t``: two divisions with quotients at most one in size, without a square that
    can overflow or underflow. A component whose ``t`` is at most
    ``eps * (row_count + n_free) * max(t)`` is set to zero, as ``numpy.linalg.lstsq`` with
    ``rcond=None`` does for the augmented matrix.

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
