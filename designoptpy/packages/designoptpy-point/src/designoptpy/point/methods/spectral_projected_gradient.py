# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Spectral projected gradient for a smooth scalar merit on a box.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

The Barzilai-Borwein (BB) method estimates inverse curvature with a scalar sigma.
For a displacement s and gradient change y, BB1 fits ``s / sigma ≈ y`` by least squares.
BB2 fits ``sigma * y ≈ s``. Both use only the last step. A positive bounded sigma
keeps the direction useful when the curvature estimate fails.

The second spectral projected gradient method of Birgin, Martínez and Raydan (2000)
projects once per search. It forms ``d = clip(x - sigma * g) - x`` for the merit gradient g.
The box contains the whole segment from x to x + d. Each nonzero component of d opposes
the corresponding gradient component, so the slope ``g @ d`` is negative for nonzero d.

A spectral step can overshoot in directions of high curvature. The nonmonotone Armijo
test permits a temporary rise in the objective to preserve progress along other directions.
It accepts a multiplier t when ``f(x + t*d) <= reference + c*t*(g @ d)``. The reference
is the largest recent accepted merit, including the current value. Backtracking contracts
t by a fixed factor after a rejection.

The scalar includes configured constraint terms. Only the box enters the projection.
The shared projected-gradient test in :mod:`designoptpy.point.methods` checks first-order
stationarity of that scalar. It cannot certify a minimum or stationarity under general
constraints. The spectral displacement can be small because of the box width or sigma,
so its size gives no such evidence.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> from designoptpy.point.methods.spectral_projected_gradient import spectral_projected_gradient
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda x: (x[:, 0] - 3.0)**2 + (x[:, 1] - 0.5)**2,
...     initial_design=[0.0, 0.0], lower=[0.0, 0.0], upper=[1.0, 1.0],
... )
>>> result = spectral_projected_gradient(problem)
>>> result.success and np.allclose(result.point, [1.0, 0.5])
True
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.differentiation import (
    DEFAULT_GRADIENT_STEP,
    FirstDerivativeStencil,
    _evaluation_batch_size,
    _positive_coordinate_control,
    _relative_points,
)
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods._gradient import (
    GradientFunction,
    _budget_message,
    _evaluate_design,
    _LineGradients,
    _projected_gradient,
    _single_initial_point,
)
from designoptpy.point.problem import OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    GradientIteration,
    GradientOptimizationResult,
    LineSearchIteration,
    LineSearchResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class SpectralProjectedGradientOptions(ImmutableArrayRecord):
    """Controls for :func:`spectral_projected_gradient`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    memory : int, default=10
        Number of latest merit values in the reference maximum, at least 1.
        The initial value starts the window. A length of 1 makes the search monotone.
    spectral_step : {"bb1", "bb2", "alternating"}, default="bb1"
        Barzilai-Borwein update. Alternating uses BB1 after odd steps and BB2 after even ones.
    initial_spectral_step : float, default=1.0
        Initial sigma, in the closed interval between the two spectral limits.
    min_spectral_step, max_spectral_step : float, defaults=1e-10, 1e10
        Positive finite lower and upper limits on sigma. The upper limit is also the
        fallback for nonpositive curvature or an unavailable quotient.
    sufficient_decrease_fraction : float, default=1e-4
        Fraction c of the predicted decrease required from the reference, in (0, 1).
    step_contraction_factor : float, default=0.5
        Multiplier reduction factor after each rejection, in (0, 1).
    max_line_search_iterations : int, default=60
        Maximum trial count per search, at least 1.
    max_iterations : int, default=200
        Maximum number of steps, at least 0. Zero evaluates only the initial design.
    max_evaluations : int | None, default=None
        Positive cap on objective and nonlinear constraint rows together, including the
        final check. None uses only the problem budget. The tighter limit applies.
    gradient_tolerance : float, default=1e-6
        Finite nonnegative relative tolerance for the shared projected-gradient test.
    gradient_step : float | FloatArray, default=cbrt(eps)
        Positive finite difference step, scalar or one value per coordinate.
    typical_x : float | FloatArray, default=1.0
        Positive finite coordinate scale, scalar or one value per coordinate.
    use_relative_step_size : bool, default=True
        True scales steps by ``max(abs(x), typical_x)`` per coordinate. False uses absolute steps.
    first_derivative_stencil : {"three-point", "two-point"}, default="three-point"
        Nominal gradient stencil. Tradeoff: two points use fewer probes with first-order
        truncation error instead of second-order error.
    gradient_relative_points : tuple[int, ...] | None, default=None
        At least two distinct integer stencil offsets, incompatible with "two-point".
        None uses the nominal stencil.
    evaluation_batch_size : int | None, default=1
        Positive limit on probe rows per call. None sends the whole sweep.
    retain_derivatives : bool, default=True
        False stores empty gradient and direction arrays.
    retain_derivative_records : bool, default=False
        True keeps finite-difference probe designs and values in each step.
    retain_line_search : bool, default=True
        True keeps the Armijo trials. False stores None.
    retain_evaluations : bool, default=True
        True keeps each accepted merit decomposition. False stores None.
    history_stride : int, default=1
        Keep the first, latest and every nth record for a positive stride n.
    history_limit : int | None, default=None
        Positive cap on the most recent retained records. None keeps all selected records.
        Neither history control changes the search window.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization and constraint merit terms.
    stop_callback : StopCallback | None, default=None
        Receives each completed iteration, including a rejected search. True requests a stop.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type, value or combination.
    """

    memory: int = 10
    spectral_step: Literal["bb1", "bb2", "alternating"] = "bb1"
    initial_spectral_step: float = 1.0
    min_spectral_step: float = 1e-10
    max_spectral_step: float = 1e10
    sufficient_decrease_fraction: float = 1e-4
    step_contraction_factor: float = 0.5
    max_line_search_iterations: int = 60
    max_iterations: int = 200
    max_evaluations: int | None = None
    gradient_tolerance: float = 1e-6
    gradient_step: float | FloatArray = DEFAULT_GRADIENT_STEP
    typical_x: float | FloatArray = 1.0
    use_relative_step_size: bool = True
    first_derivative_stencil: FirstDerivativeStencil = "three-point"
    gradient_relative_points: tuple[int, ...] | None = None
    evaluation_batch_size: int | None = 1
    retain_derivatives: bool = True
    retain_derivative_records: bool = False
    retain_line_search: bool = True
    retain_evaluations: bool = True
    history_stride: int = 1
    history_limit: int | None = None
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check the spectral limits and the solver controls before evaluation."""
        _normalize_real_fields(self)
        for name in ("memory", "max_line_search_iterations", "history_stride"):
            validate_integer(getattr(self, name), name, minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        for name in ("max_evaluations", "history_limit"):
            value = getattr(self, name)
            if value is not None:
                validate_integer(value, name, minimum=1)
        for name in ("min_spectral_step", "initial_spectral_step", "max_spectral_step"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not self.min_spectral_step <= self.initial_spectral_step <= self.max_spectral_step:
            raise ValueError(
                "Require min_spectral_step <= initial_spectral_step <= max_spectral_step."
            )
        if not np.isfinite(self.gradient_tolerance) or self.gradient_tolerance < 0.0:
            raise ValueError("gradient_tolerance must be finite and nonnegative.")
        for name in ("sufficient_decrease_fraction", "step_contraction_factor"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} must lie in (0, 1).")
        for name in ("gradient_step", "typical_x"):
            object.__setattr__(self, name, _positive_coordinate_control(getattr(self, name), name))
        for name in (
            "use_relative_step_size",
            "retain_derivatives",
            "retain_derivative_records",
            "retain_line_search",
            "retain_evaluations",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        object.__setattr__(
            self,
            "spectral_step",
            parse_choice(self.spectral_step, ("bb1", "bb2", "alternating"), name="spectral_step"),
        )
        object.__setattr__(
            self,
            "first_derivative_stencil",
            parse_choice(
                self.first_derivative_stencil,
                ("three-point", "two-point"),
                name="first_derivative_stencil",
            ),
        )
        object.__setattr__(
            self,
            "gradient_relative_points",
            _relative_points(self.gradient_relative_points, "gradient_relative_points", 2),
        )
        object.__setattr__(
            self, "evaluation_batch_size", _evaluation_batch_size(self.evaluation_batch_size)
        )
        if (
            self.gradient_relative_points is not None
            and self.first_derivative_stencil == "two-point"
        ):
            raise ValueError(
                'gradient_relative_points conflicts with first_derivative_stencil="two-point".'
            )
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SpectralProjectedGradientIteration(GradientIteration):
    """One spectral projection and the search along its feasible segment.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    spectral_step : float
        Positive sigma used before projection. The inherited ``step_size`` is the accepted
        fraction of the projected direction, or zero after a rejection.
    reference_value : float
        Largest merit in the window before the search.
    """

    spectral_step: float
    reference_value: float


def spectral_projected_gradient(
    problem: OptimizationProblem,
    *,
    options: SpectralProjectedGradientOptions | None = None,
    gradient_function: GradientFunction | None = None,
) -> GradientOptimizationResult:
    """Minimize a smooth merit with spectral projected gradient.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    The objective may rise between iterations by design. Only the shared projected-gradient
    test can establish convergence. The solver checks the last permitted step too.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous start with finite or outward infinite bounds. The objective receives
        design rows and returns one scalar or vector per row.
    options : SpectralProjectedGradientOptions | None
        None uses the defaults.
    gradient_function : GradientFunction | None
        Optional ``(scalar, point) -> gradient`` callback for the full merit. The scalar takes
        one design vector. Return one finite derivative per coordinate of the copied vector
        ``point``. None selects bound-aware finite differences.

    Returns
    -------
    GradientOptimizationResult
        Last accepted design, counts and retained :class:`SpectralProjectedGradientIteration`
        records. A denied initial evaluation leaves a NaN objective. A nonfinite initial
        merit or an unrepresentable slope gives NUMERICAL_ERROR.

    Raises
    ------
    TypeError, ValueError
        The options type, problem domain, initial design count or callback output is invalid.
    """
    options = SpectralProjectedGradientOptions() if options is None else options
    if type(options) is not SpectralProjectedGradientOptions:
        raise TypeError("options must be SpectralProjectedGradientOptions.")
    capped = (
        problem
        if options.max_evaluations is None
        else with_row_cap(problem, options.max_evaluations)
    )
    result = _spectral_projected_gradient(
        capped, options=options, gradient_function=gradient_function
    )
    return replace(result, problem=problem) if capped is not problem else result


@account_evaluations
def _spectral_projected_gradient(
    problem: OptimizationProblem,
    *,
    options: SpectralProjectedGradientOptions,
    gradient_function: GradientFunction | None,
) -> GradientOptimizationResult:
    """Run :func:`spectral_projected_gradient` with the effective row budget."""
    bounds = problem.bounds
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    gradients = _LineGradients(evaluator, bounds, options, gradient_function)
    current = initial = _single_initial_point(problem)
    value = initial_value = float("nan")
    history: list[SpectralProjectedGradientIteration] = []
    completed = 0
    final_norm: float | None = None
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    try:
        value, evaluation = _evaluate_design(evaluator, current, options.retain_evaluations)
        initial_value = value
        window = [value]
        previous_gradient: FloatArray | None = None
        previous = initial
        sigma = options.initial_spectral_step
        threshold = options.gradient_tolerance
        if not np.isfinite(value):
            status = OptimizationStatus.NUMERICAL_ERROR
            message = "The initial merit is infinite. A finite starting value is required."

        # One gradient serves the stationarity test, the spectral update and the direction.
        while options.max_iterations > 0 and np.isfinite(value):
            gradient, derivative = gradients.at_iterate(current, value)
            projected, _ = _projected_gradient(gradient, current, bounds)
            final_norm = float(np.linalg.norm(projected, ord=np.inf))
            if completed == 0:
                threshold = options.gradient_tolerance * max(1.0, final_norm)
            if not np.isfinite(threshold):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The projected-gradient tolerance overflowed."
                break
            if final_norm <= threshold:
                status = OptimizationStatus.CONVERGED
                message = f"Projected gradient norm {final_norm:.3g} is within {threshold:.3g}."
                break
            if completed == options.max_iterations:
                break

            if previous_gradient is not None:
                # The secant pair uses the actual displacement and the full gradient change.
                with np.errstate(over="ignore"):
                    sigma = _spectral_step(
                        current - previous, gradient - previous_gradient, completed, options
                    )

            # Project the full step once. A shorter step follows this segment.
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                endpoint = np.clip(current - sigma * gradient, bounds.lower, bounds.upper)
                direction = endpoint - current
                slope = float(gradient @ direction)
            if not np.any(direction):
                status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
                message = "The spectral projection cannot change stored coordinates."
                break
            if not np.isfinite(slope) or slope >= 0.0:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The projected direction has no finite negative slope."
                break

            reference = max(window)
            step = 1.0
            trials: list[LineSearchIteration] = []
            if options.retain_line_search:
                # The start anchors the trace, but its known value costs no new evaluation.
                trials.append(
                    LineSearchIteration(
                        iteration=0,
                        search_type="backtracking",
                        step_size=0.0,
                        point=current,
                        objective=value,
                        working_interval=(0.0, 1.0),
                        directional_derivative=slope,
                    )
                )
            accepted = False
            for index in range(1, options.max_line_search_iterations + 1):
                # Use the exact projected endpoint to avoid cancellation in x + (endpoint - x).
                trial = (
                    endpoint
                    if step == 1.0
                    else np.clip(current + step * direction, bounds.lower, bounds.upper)
                )
                if np.array_equal(trial, current):
                    break
                trial_value, trial_evaluation = _evaluate_design(
                    evaluator, trial, options.retain_evaluations
                )
                if options.retain_line_search:
                    trials.append(
                        LineSearchIteration(
                            iteration=index,
                            search_type="backtracking",
                            step_size=step,
                            point=trial,
                            objective=trial_value,
                            working_interval=(0.0, step),
                        )
                    )
                if trial_value <= reference + options.sufficient_decrease_fraction * step * slope:
                    accepted = True
                    break
                step *= options.step_contraction_factor

            if accepted:
                previous, previous_gradient = current, gradient
                current, value, evaluation = trial, trial_value, trial_evaluation
                final_norm = None
                window.append(value)
                if len(window) > options.memory:
                    window.pop(0)
            else:
                previous = current
                step = 0.0

            search = None
            if options.retain_line_search:
                search = LineSearchResult(
                    step_size=step,
                    iterations=tuple(trials),
                    converged=accepted,
                    accepted_trial=trials[-1] if accepted else None,
                    last_rejected_trial=None if accepted else trials[-1],
                    accepted_evaluation=evaluation if accepted else None,
                    n_evaluations=len(trials) - 1,
                )
            completed += 1
            history.append(
                SpectralProjectedGradientIteration(
                    iteration=completed,
                    starting_point=previous,
                    point=current,
                    objective_value=value,
                    evaluation=evaluation,
                    gradient=gradient if options.retain_derivatives else np.empty(0),
                    gradient_record=derivative,
                    search_direction=direction if options.retain_derivatives else np.empty(0),
                    step_size=step,
                    line_search=search,
                    spectral_step=sigma,
                    reference_value=reference,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if not accepted:
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = "No trial met the nonmonotone Armijo condition."
                break
    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)

    return GradientOptimizationResult(
        problem=problem,
        point=current,
        objective_value=value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed,
        counts=EvaluationCounts(gradient=gradients.calls),
        initial_point=initial,
        initial_objective_value=initial_value,
        history=tuple(history),
        projected_gradient_norm=final_norm,
    )


def _spectral_step(
    s: FloatArray, y: FloatArray, completed: int, options: SpectralProjectedGradientOptions
) -> float:
    """Estimate inverse curvature from displacement s and gradient change y."""
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        curvature = s @ y
        if not np.isfinite(curvature) or curvature <= 0.0:
            return options.max_spectral_step
        use_bb1 = options.spectral_step == "bb1" or (
            options.spectral_step == "alternating" and completed % 2 == 1
        )
        if use_bb1:
            quotient = (s @ s) / curvature
        else:
            squared_norm = y @ y
            if not np.isfinite(squared_norm):
                return options.max_spectral_step
            quotient = curvature / squared_norm
    if not np.isfinite(quotient):
        return options.max_spectral_step
    return float(np.clip(quotient, options.min_spectral_step, options.max_spectral_step))
