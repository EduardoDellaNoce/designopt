# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Truncated Newton minimization with bounds and a line search.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Newton's equation ``H d = -g`` gives a stationary step for the local quadratic
model of a twice differentiable scalar merit. The gradient g and Hessian H
include the configured constraint terms. Only the box acts directly on the step.
Each solve holds fixed coordinates and coordinates where the negative gradient
points out of the box. Conjugate gradients (CG) solve the remaining equations
using Hessian-vector products. This avoids storing a dense Hessian.

A forcing term sets the target residual relative to the starting residual.
A loose target saves products far from a solution. Tightening it near a solution
can recover fast local convergence when the free Hessian is positive definite
and the line search accepts full steps (Dembo, Eisenstat and Steihaug, 1982).
Nonpositive curvature breaks the CG model minimization. The solver then keeps
the previous CG step or uses the projected negative gradient on the first pass.

The solver projects the direction and searches as far as the first bound.
The projected-gradient test of :mod:`designoptpy.point.methods` checks the
initial design and each accepted step. It can pass at a saddle before any
curvature test runs. It gives no stationarity guarantee for separate constraints.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point.problem import OptimizationProblem
>>> from designoptpy.point.methods.truncated_newton import truncated_newton
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda x: (x[:, 0] - 2)**2,
...     initial_design=[0.0], lower=[-1.0], upper=[1.0])
>>> result = truncated_newton(problem, gradient_function=lambda f, x: 2 * (x - 2),
...                          hessian_vector_function=lambda x, v: 2 * v)
>>> result.success and np.array_equal(result.point, [1.0])
True
>>> result.counts.hessian_vector_products
1
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.differentiation import (
    DEFAULT_GRADIENT_STEP,
    FirstDerivativeStencil,
    HessianVectorFunction,
    _evaluation_batch_size,
    _positive_coordinate_control,
    _relative_points,
    hessian_vector_product,
)
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.line_search import backtracking_search
from designoptpy.point.methods._gradient import (
    GradientFunction,
    LineSearch,
    _bounded_step_point,
    _budget_message,
    _evaluate_design,
    _LineGradients,
    _project_direction,
    _projected_gradient,
    _rejection_message,
    _single_initial_point,
    _TrialRecorder,
    _validated_line_search,
)
from designoptpy.point.problem import OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    GradientIteration,
    GradientOptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class TruncatedNewtonOptions(ImmutableArrayRecord):
    """Options of :func:`truncated_newton`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    max_iterations : int, default=100
        Maximum number of line searches, at least zero. Zero evaluates only the start.
    max_evaluations : int | None, default=None
        Positive cap on objective and nonlinear constraint rows together.
        None uses only the problem budget.
    gradient_tolerance : float, default=1e-6
        Finite nonnegative relative tolerance for the projected-gradient infinity norm.
        See :mod:`designoptpy.point.methods` for the stationarity test.
    forcing : {"superlinear", "quadratic", "constant"}, default="superlinear"
        For projected-gradient Euclidean norm p, the relative residual targets
        are ``min(0.5, sqrt(p))``, ``min(0.5, p)`` and ``0.5``, respectively.
        Tradeoff: a smaller target can save outer steps but costs more products.
    max_inner_iterations : int | None, default=None
        Positive limit on conjugate gradient (CG) iterations per step.
        None uses the number of variables. Tradeoff: a smaller limit saves
        products but can require more line searches.
    preconditioner : {"none", "diagonal"}, default="none"
        Diagonal preconditioning divides each residual component by the magnitude
        of its Hessian diagonal entry. Zero entries use unit scaling.
        Tradeoff: improved scaling can save CG iterations but costs one extra
        product per free variable at each step.
    hessian_vector_difference : {"one-sided", "central"} | None, default=None
        Scheme for :func:`~designoptpy.point.hessian_vector_product`.
        None uses the product callback if supplied, else one-sided differences.
        An explicit scheme excludes the callback. Tradeoff: central differences
        can reduce truncation error at the cost of a second gradient probe.
    gradient_step : float | FloatArray, default=cbrt(eps)
        Finite positive gradient step, scalar or one per variable. See
        :class:`~designoptpy.point.LocalOptions` for the numerical-gradient controls.
    typical_x : float | FloatArray, default=1.0
        Finite positive scale for relative steps, scalar or one per variable.
    use_relative_step_size : bool, default=True
        Scale steps by ``max(abs(x), typical_x)``. False uses absolute steps.
    first_derivative_stencil : {"three-point", "two-point"}, default="three-point"
        Gradient stencil. Tradeoff: two points save probes but increase truncation error.
    gradient_relative_points : tuple[int, ...] | None, default=None
        At least two distinct integer offsets for a general gradient stencil.
        This excludes the two-point choice. None uses the nominal stencil.
    evaluation_batch_size : int | None, default=1
        Positive maximum number of gradient probe rows per call. None sends all rows.
    retain_derivatives : bool, default=True
        Keep gradients and search directions. False stores empty vectors.
    retain_derivative_records : bool, default=False
        Keep the finite-difference record of each starting gradient.
    retain_line_search : bool, default=True
        Keep the line-search result for each retained step.
    retain_evaluations : bool, default=True
        Keep the merit decomposition of each accepted design.
    history_stride : int, default=1
        Positive interval between records. The first and latest also survive thinning.
    history_limit : int | None, default=None
        Positive limit on the latest records after thinning. None keeps all.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization and constraint merit terms.
    stop_callback : StopCallback | None, default=None
        A true return stops after a completed search, including a rejected search.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type, value or combination.
    """

    max_iterations: int = 100
    max_evaluations: int | None = None
    gradient_tolerance: float = 1e-6
    forcing: Literal["superlinear", "quadratic", "constant"] = "superlinear"
    max_inner_iterations: int | None = None
    preconditioner: Literal["none", "diagonal"] = "none"
    hessian_vector_difference: Literal["one-sided", "central"] | None = None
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
        """Check the domains and freeze the coordinate controls."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        for name in ("max_evaluations", "max_inner_iterations", "history_limit"):
            value = getattr(self, name)
            if value is not None:
                validate_integer(value, name, minimum=1)
        if not np.isfinite(self.gradient_tolerance) or self.gradient_tolerance < 0:
            raise ValueError("gradient_tolerance must be finite and nonnegative.")
        for name, choices in (
            ("forcing", ("superlinear", "quadratic", "constant")),
            ("preconditioner", ("none", "diagonal")),
            ("first_derivative_stencil", ("three-point", "two-point")),
            ("hessian_vector_difference", ("one-sided", "central")),
        ):
            if name == "hessian_vector_difference" and self.hessian_vector_difference is None:
                continue
            object.__setattr__(self, name, parse_choice(getattr(self, name), choices, name=name))
        for name in ("gradient_step", "typical_x"):
            object.__setattr__(self, name, _positive_coordinate_control(getattr(self, name), name))
        object.__setattr__(
            self, "evaluation_batch_size", _evaluation_batch_size(self.evaluation_batch_size)
        )
        object.__setattr__(
            self,
            "gradient_relative_points",
            _relative_points(self.gradient_relative_points, "gradient_relative_points", 2),
        )
        if (
            self.gradient_relative_points is not None
            and self.first_derivative_stencil == "two-point"
        ):
            raise ValueError(
                'gradient_relative_points conflicts with first_derivative_stencil="two-point".'
            )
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
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


type _InnerExit = Literal["residual", "negative_curvature", "limit"]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TruncatedNewtonIteration(GradientIteration):
    """One line search and its inner conjugate gradient (CG) solve.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    inner_iterations : int
        CG passes, including a pass that detected nonpositive curvature.
    inner_exit : {"residual", "negative_curvature", "limit"}
        The residual met its target, curvature was nonpositive, or CG reached its limit.
    hessian_vector_products : int
        Completed products in this step, including diagonal preconditioning.
    """

    inner_iterations: int
    inner_exit: _InnerExit
    hessian_vector_products: int


def _newton_direction(
    projected: FloatArray,
    blocked: BoolArray,
    product: Callable[[FloatArray], FloatArray],
    options: TruncatedNewtonOptions,
) -> tuple[FloatArray, int, _InnerExit]:
    """Solve the free Newton equations from a zero step by preconditioned CG."""
    with np.errstate(over="raise"):
        initial_norm = float(np.hypot.reduce(projected))
    eta = 0.5
    if options.forcing == "superlinear":
        eta = min(eta, float(np.sqrt(initial_norm)))
    elif options.forcing == "quadratic":
        eta = min(eta, initial_norm)
    target = eta * initial_norm
    if not np.isfinite(target):
        raise FloatingPointError("The CG residual target exceeds the floating-point range.")

    # Each coordinate vector exposes one diagonal entry without storing a matrix.
    # An indefinite Hessian still needs a positive definite preconditioner.
    diagonal = np.ones_like(projected)
    if options.preconditioner == "diagonal":
        basis = np.zeros_like(projected)
        for i in np.flatnonzero(~blocked):
            basis[i] = 1.0
            diagonal[i] = abs(product(basis)[i]) or 1.0
            basis[i] = 0.0

    step = np.zeros_like(projected)
    residual = -projected
    with np.errstate(over="raise", invalid="raise"):
        direction = residual / diagonal
        energy = float(residual @ direction)
    limit = options.max_inner_iterations or projected.size
    for inner in range(1, limit + 1):
        if energy <= 0.0 or not np.isfinite(energy):
            raise FloatingPointError("The preconditioned residual lost its positive norm.")
        image = product(direction)
        # Restrict the result too. Coupling could otherwise move held coordinates.
        image[blocked] = 0.0
        with np.errstate(over="raise", invalid="raise"):
            curvature = float(direction @ image)
            if not np.isfinite(curvature):
                raise FloatingPointError("CG curvature exceeds the floating-point range.")
            if curvature <= 0.0:
                # A zero step triggers the projected-gradient fallback in _project_direction.
                return step, inner, "negative_curvature"
            alpha = energy / curvature
            if not np.isfinite(alpha) or alpha == 0.0:
                raise FloatingPointError("The CG step length is outside the floating-point range.")
            step += alpha * direction
            residual -= alpha * image
            if np.hypot.reduce(residual) <= target:
                return step, inner, "residual"
            if inner == limit:
                break
            scaled = residual / diagonal
            next_energy = float(residual @ scaled)
            direction = scaled + (next_energy / energy) * direction
            energy = next_energy
    return step, limit, "limit"


def truncated_newton(
    problem: OptimizationProblem,
    *,
    options: TruncatedNewtonOptions | None = None,
    gradient_function: GradientFunction | None = None,
    hessian_vector_function: HessianVectorFunction | None = None,
    line_search: LineSearch | None = None,
) -> GradientOptimizationResult:
    """Minimize a smooth scalar merit with line-search Newton steps and bounds.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous problem with one initial design. Outward infinite bounds are allowed.
    options : TruncatedNewtonOptions | None
        None uses the defaults.
    gradient_function : GradientFunction | None
        Callback ``(scalar, point) -> gradient`` of the evaluator merit.
        Both vectors have shape (n_variables,). None uses bound-aware differences.
    hessian_vector_function : HessianVectorFunction | None
        Callback ``(point, vector) -> H(point) @ vector`` for the same merit.
        Each vector has shape (n_variables,). Supply a symmetric linear operator.
        None differences gradients. Differencing numerical gradients can amplify
        rounding error. An analytic gradient or product improves reliability.
    line_search : LineSearch | None
        None uses :func:`~designoptpy.point.backtracking_search` (Armijo).
        Pass ``strong_wolfe_search`` or ``approximate_wolfe_search`` for a Wolfe test.
        See :class:`~designoptpy.point.LineSearch` for custom searches.

    Returns
    -------
    GradientOptimizationResult
        Final design, projected-gradient norm when available, counts and retained
        :class:`TruncatedNewtonIteration` records. Each attempted inner solve counts
        as one subproblem. A denied initial evaluation leaves a NaN objective.

    Raises
    ------
    TypeError, ValueError
        Invalid problem, options or callback contract, or no usable gradient probe
        along a requested direction. Supply an analytic product in the last case.
    FloatingPointError
        The conjugate gradient arithmetic or the search slope exceeds the numerical range.
    """
    options = TruncatedNewtonOptions() if options is None else options
    if not isinstance(options, TruncatedNewtonOptions):
        raise TypeError("options must be TruncatedNewtonOptions.")
    for name, callback in (
        ("gradient_function", gradient_function),
        ("hessian_vector_function", hessian_vector_function),
        ("line_search", line_search),
    ):
        if callback is not None and not callable(callback):
            raise TypeError(f"{name} must be callable.")
    if hessian_vector_function is not None and options.hessian_vector_difference is not None:
        raise ValueError("hessian_vector_difference conflicts with hessian_vector_function.")
    capped = (
        problem
        if options.max_evaluations is None
        else with_row_cap(problem, options.max_evaluations)
    )
    result = _truncated_newton(
        capped,
        options=options,
        gradient_function=gradient_function,
        hessian_vector_function=hessian_vector_function,
        line_search=backtracking_search if line_search is None else line_search,
    )
    return result if capped is problem else replace(result, problem=problem)


@account_evaluations
def _truncated_newton(
    problem: OptimizationProblem,
    *,
    options: TruncatedNewtonOptions,
    gradient_function: GradientFunction | None,
    hessian_vector_function: HessianVectorFunction | None,
    line_search: LineSearch,
) -> GradientOptimizationResult:
    """Run the bounded Newton iteration inside the row budget."""
    current = _single_initial_point(problem)
    initial = current.copy()
    initial_value = value = float("nan")
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    bounds = problem.bounds
    gradients = _LineGradients(evaluator, bounds, options, gradient_function)
    history: list[TruncatedNewtonIteration] = []
    completed = subproblems = products = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    final_norm: float | None = None
    scale = 1.0

    def probe_gradient(point: FloatArray) -> FloatArray:
        """Charge the gradient probes even if the second probe exceeds the budget."""
        return gradients.evaluate(point, None)[0]

    def product(vector: FloatArray) -> FloatArray:
        """Apply the Hessian at the current design and count completed products."""
        nonlocal products
        result = hessian_vector_product(
            current,
            vector,
            bounds=bounds,
            hessian_vector_function=hessian_vector_function,
            gradient=probe_gradient if hessian_vector_function is None else None,
            gradient_at_point=gradient if hessian_vector_function is None else None,
            difference=options.hessian_vector_difference or "one-sided",
        )
        products += int(np.any(vector))
        return result

    try:
        value, evaluation = _evaluate_design(evaluator, current, options.retain_evaluations)
        initial_value = value
        while options.max_iterations > 0:
            # Test the accepted design before CG, also after the final permitted step.
            if not np.isfinite(value):
                status = OptimizationStatus.NO_FINITE_CANDIDATE
                message = "The merit is not finite at the current design."
                break
            gradient, gradient_record = gradients.at_iterate(current, value)
            projected, blocked = _projected_gradient(gradient, current, bounds)
            final_norm = float(np.linalg.norm(projected, ord=np.inf))
            if completed == 0:
                scale = max(1.0, final_norm)
            # At tolerance >= 1 the initial design always passes. Short-circuit
            # that case to avoid overflow while keeping zero tolerance exact.
            if options.gradient_tolerance >= 1 or final_norm <= options.gradient_tolerance * scale:
                status = OptimizationStatus.CONVERGED
                message = (
                    f"Projected gradient norm {final_norm:.3g} is within "
                    f"gradient_tolerance times the initial scale {scale:.3g}."
                )
                break
            if completed == options.max_iterations:
                break

            # Equal bounds hold even zero-gradient components against Hessian coupling.
            blocked |= bounds.lower == bounds.upper
            subproblems += 1
            previous_products = products
            direction, inner, reason = _newton_direction(projected, blocked, product, options)
            direction, fallback = _project_direction(direction, gradient, current, bounds)
            maximum_step = float(bounds.maximum_step(current, direction)[0])
            trials = _TrialRecorder(evaluator, options.retain_evaluations, gradients)
            with np.errstate(over="raise", invalid="raise"):
                slope = float(gradient @ direction)
            search = line_search(
                trials,
                current,
                direction,
                maximum_step,
                directional_derivative=slope,
                starting_value=value,
                trial_gradient=trials.gradient,
                bounds=bounds,
            )
            search = _validated_line_search(search, maximum_step)
            step_size = search.step_size if search.converged else 0.0
            endpoint = _bounded_step_point(current, step_size, direction, bounds)
            unchanged = np.array_equal(endpoint, current)
            if not unchanged:
                value, evaluation = trials.value_at(endpoint)
                final_norm = None

            completed += 1
            history.append(
                TruncatedNewtonIteration(
                    iteration=completed,
                    point=endpoint,
                    objective_value=value,
                    evaluation=evaluation,
                    starting_point=current,
                    gradient=gradient if options.retain_derivatives else np.empty(0),
                    search_direction=direction if options.retain_derivatives else np.empty(0),
                    step_size=step_size,
                    line_search=search if options.retain_line_search else None,
                    descent_fallback=fallback,
                    gradient_record=gradient_record,
                    inner_iterations=inner,
                    inner_exit=reason,
                    hessian_vector_products=products - previous_products,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            current = endpoint
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if not search.converged:
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = (
                    "Backtracking found no step meeting the Armijo decrease test."
                    if line_search is backtracking_search
                    else _rejection_message(search)
                )
                break
            if unchanged:
                status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
                message = "The accepted nonstationary step cannot change stored coordinates."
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
        counts=EvaluationCounts(
            gradient=gradients.calls,
            subproblems=subproblems,
            hessian_vector_products=products,
        ),
        initial_point=initial,
        initial_objective_value=initial_value,
        history=tuple(history),
        projected_gradient_norm=final_norm,
    )
