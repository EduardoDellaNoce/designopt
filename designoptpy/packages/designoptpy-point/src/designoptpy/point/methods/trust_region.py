# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Minimize a bounded evaluator scalar through accepted or rejected Newton trust-region trials.

The method accepts one continuous starting point, finite or outward infinite bounds, and optional
analytic gradient and Hessian callbacks. It returns the retained design, evaluator scalar, counts,
and trial and model-agreement history. It uses the actual-to-predicted reduction to accept a trial
and adjust its Euclidean trust radius. It keeps rejected trials in history while retaining the
last accepted design. At the initial design and after each accepted trial, the method reports
CONVERGED when the infinity norm of the projected gradient, the gradient with blocked components
zero, is at most ``gradient_tolerance * max(1, ||pg_0||_inf)``. A budget denial returns
MAX_EVALUATIONS at the last accepted design. Final constraint feasibility must also pass before
success is reported.

The local model is m(p) = f(x) + g.T p + p.T B p / 2. Steihaug conjugate gradient (CG)
approximately solves B p = -g within the trust region. CG stops on a small residual, negative
curvature, the trust boundary, or its dimension budget. The method holds a coordinate whose
negative gradient points out of the box when it lies at its bound or within eight relative
machine epsilons of it. CG keeps its step zero, and the trial places the coordinate exactly on
that bound, so the next stationarity test finds it blocked.

The method truncates the proposed displacement at the first box boundary. It compares the
truncated step with a bounded Cauchy step along projected negative-gradient motion and uses the
larger predicted decrease. A coordinate that lands within rounding of the bound ahead of it is
placed on that bound. This safeguard approximates the box-constrained quadratic subproblem; it
does not solve that model exactly. Dense Hessian storage suits small or moderate problems.
First-order stationarity can hold at a saddle with zero gradient. All derivatives must describe
the complete evaluator scalar, including configured constraint terms.

The infinity norm is the largest absolute component.
A Cauchy step minimizes the quadratic model along negative-gradient motion.
A saddle can have zero gradient while decreasing along a curved direction.
The dimension budget permits at most one conjugate-gradient iteration per free coordinate.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point.problem import OptimizationProblem
>>> from designoptpy.point.methods.trust_region import trust_region
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0])
>>> result = trust_region(problem)
>>> np.allclose(result.point, [1.0], atol=1e-4)
True
>>> result.history[0].predicted_reduction > 0.0
True

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.differentiation import (
    DEFAULT_GRADIENT_STEP,
    DEFAULT_HESSIAN_STEP,
    FirstDerivativeStencil,
    _evaluation_batch_size,
    _positive_coordinate_control,
    _relative_points,
)
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods._gradient import (
    GradientFunction,
    _bounded_step_point,
    _budget_message,
    _evaluate_design,
    _gradient,
    _gradient_difference_hessian,
    _objective_hessian,
    _projected_gradient,
    _single_initial_point,
)
from designoptpy.point.methods.modified_newton import HessianFunction
from designoptpy.point.problem import OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    GradientIteration,
    GradientOptimizationResult,
    ObjectiveEvaluation,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class TrustRegionOptions(ImmutableArrayRecord):
    """Configure bounded Newton trust-region trials and conjugate gradient (CG) subproblems.

    The defaults are max_iterations=100 and gradient_tolerance=1e-6.
    The default initial, maximum, and minimum radii are 1, 100, and 1e-12.
    acceptance_threshold=0.1 requires positive actual-to-predicted agreement.
    cg_tolerance=0.1 controls the relative model residual.
    By default the options retain every trial, including rejected trials, and call
    stop_callback after each completed trial.

    The trust radius limits Euclidean step length. Conjugate gradient approximately solves the
    quadratic model through successive search directions. A Cauchy step minimizes that model along
    projected negative-gradient motion. The projected-gradient infinity norm measures the largest
    remaining bound-feasible first-order component.

    Attributes
    ----------
    max_iterations : int
        Maximum number of model trials, including rejected trials. A nonnegative integer.
    gradient_tolerance : float
        Finite nonnegative relative tolerance of the stationarity test; default ``1e-6``. The
        test passes when the infinity norm of the projected gradient, with blocked components
        zero, is at most
        ``gradient_tolerance * max(1, ||pg_0||_inf)``, with ``pg_0`` at the initial design. This
        is the rule of the other local methods; below an initial norm of one it is absolute.
    hessian_step : float | FloatArray
        Positive finite step for bound-aware numerical Hessian probes, one scalar or one value per
        design variable, relative or absolute (``use_relative_step_size``); default ``1e-4``. A
        second difference has rounding error ``O(eps / h**2)``, which a step near
        ``eps**(1/4)`` balances against its truncation error ``O(h**2)``. The default does not
        depend on the stencil: set it to match ``hessian_relative_points``.
    hessian_from_gradient : bool
        False (default) estimates a missing Hessian from objective values with the second-order
        stencil, about ``2 n**2`` objective rows. True differences the supplied
        ``gradient_function`` instead, with the step ``gradient_step``: two gradient calls per
        free coordinate and no objective row. The result is symmetrized, and ``counts.gradient``
        includes these gradient calls. It requires ``gradient_function`` and no
        ``hessian_function``; otherwise the solver raises ValueError. It raises ValueError with
        ``hessian_relative_points``. Tradeoff: the Hessian then has other truncation and
        rounding errors, so iterates, counts, and statuses can change.
    two_probe_mixed_derivatives : bool
        False (default) estimates each mixed entry of the trust-region Hessian with four corner
        probes per pair of central coordinates. True uses the two-probe mixed formula of
        :func:`~designoptpy.point.differentiation.finite_difference_hessian`: an interior
        Hessian then costs ``n**2 + n`` objective rows instead of ``2 n**2``. Tradeoff: the
        truncation error gains ``h_i h_j f_iijj / 4`` and the worst-case rounding error is about
        three times larger, so iterates, iteration counts, and statuses can change. It raises
        ValueError with ``hessian_relative_points``.
    gradient_step : float | FloatArray
        Positive finite step for bound-aware numerical gradients, one scalar or one value per
        design variable, relative or absolute (``use_relative_step_size``); default
        ``cbrt(eps)``, about ``6.1e-6``, which balances the truncation error ``O(h**2)`` of the
        three-point formulas against their rounding error ``O(eps / h)``.
    typical_x : float | FloatArray
        Positive finite typical magnitude of the design coordinates, one scalar or one value per
        design variable; default ``1.0``. Coordinate i of both stencils
        uses the step scale ``max(|x_i|, typical_x[i])``. Only relative steps use it.
    use_relative_step_size : bool
        True (default) scales each finite-difference step by ``max(|x_i|, typical_x[i])``. False
        uses the steps as absolute steps at every design, for every finite-difference derivative
        of the solver. Tradeoff: an absolute step can round away at a large coordinate; the
        stencil check then raises ValueError.
    first_derivative_stencil : {"three-point", "two-point"}
        Stencil of the finite-difference gradient; default ``"three-point"``.
        ``"two-point"`` uses one one-sided probe per free coordinate instead of two, so a
        numerical first derivative costs about half the rows. Tradeoff: the truncation error
        grows from ``O(h**2)`` to ``O(h)``. Set the step to
        :data:`~designoptpy.point.differentiation.TWO_POINT_GRADIENT_STEP` (``sqrt(eps)``) for a
        relative error near ``1e-8``; the default step gives about ``6e-6``. The stationarity
        test then uses the less accurate derivative, so iterates, counts, and statuses near a
        tolerance can change.
    gradient_relative_points : tuple[int, ...] | None
        None (default) keeps the nominal stencil of ``first_derivative_stencil``. A tuple of at
        least two distinct integers selects a general stencil of
        :func:`designoptpy.core.numdiff.gradient` with ``gradient_step``,
        ``use_relative_step_size``, ``typical_x``, ``evaluation_batch_size``, the problem bounds,
        and the current objective value. It raises ValueError with
        ``first_derivative_stencil="two-point"``. Tradeoff: more rows per gradient; set the step
        to match the stencil (see :class:`designoptpy.point.LocalOptions`).
    hessian_relative_points : tuple[int, ...] | None
        None (default) keeps the nominal three-point Hessian stencil. A tuple of at least three
        distinct integers selects a general stencil of :func:`designoptpy.core.numdiff.hessian`
        for the trust-region Hessian, with ``hessian_step``, ``use_relative_step_size``,
        ``typical_x``, ``evaluation_batch_size``, the problem bounds, and the current objective
        value. The gradient keeps its own sweep. It raises ValueError with
        ``two_probe_mixed_derivatives`` or ``hessian_from_gradient``. Tradeoff: about
        ``(k - 1)**2`` rows per coordinate pair for ``k`` offsets.
    evaluation_batch_size : int | None
        Largest number of finite-difference probe rows in one objective call; default ``1``,
        one design row per call. None sends all probe designs of one sweep (gradient or Hessian)
        to the objective in one call; an integer ``k >= 2`` cuts each sweep into consecutive
        calls of at most ``k`` rows. The derivative is the same for an objective that treats its
        rows independently.
        :class:`designoptpy.point.LocalOptions` states the tradeoffs: a large call is admitted
        or denied as a whole by an evaluation budget, the batch counts fall, and an objective
        that accepts only one design per call needs ``1``.
    initial_radius, maximum_radius, minimum_radius : float
        Positive Euclidean radii. A trial that shrinks the radius below the minimum, without an
        accepted stationary design, terminates without claiming convergence.
    acceptance_threshold : float
        Required actual/predicted reduction ratio, strictly between zero and 0.25.
        Ratios below 0.25 shrink the radius to a quarter; ratios above 0.75 double it when the
        step reaches at least 0.9 times the radius. These update constants are fixed
        (Nocedal and Wright, Algorithm 4.1).
    cg_tolerance : float
        Relative residual tolerance for the truncated conjugate-gradient solve, in (0, 1).
    retain_derivatives : bool
        Whether each trial record keeps the gradient, the trial step, and the Hessian; default
        True. False stores empty arrays (shapes ``(0,)`` and ``(0, 0)``), so the history no
        longer grows with ``n_variables**2`` per trial and a rejected trial no longer copies the
        Hessian again. Results, counts, and statuses do not change.
    retain_derivative_records : bool
        False (default) keeps no finite-difference record. True stores in a trial record the
        :class:`~designoptpy.core.numdiff.DerivativeResult` of the gradient and of the Hessian
        that the iteration computed by finite differences (``gradient_record``,
        ``hessian_record``): the evaluated probe designs, their objective values, the stencil
        offsets, the requested steps, and the row count. A rejected trial reuses the derivatives
        of its unchanged design, so the next record holds None. The switch is independent of
        ``retain_derivatives`` and of history thinning. Tradeoff: a gradient record holds about
        ``2 n`` rows and a Hessian record about ``2 n**2`` rows of ``n`` coordinates; iterates,
        counts, and statuses do not change.
    history_stride : int
        The history retains the first, the latest, and each stride-th iteration. A positive
        integer.
    history_limit : int | None
        Maximum retained iteration records after stride thinning. None keeps every selected
        record; a positive cap keeps the most recent records. Counts and ``n_iterations`` still
        include every trial.
    evaluation : EvaluationOptions
        Scalarization and optional constraint terms.
    stop_callback : StopCallback | None
        Called on every completed trial, including rejected trials.
    """

    max_iterations: int = 100
    gradient_tolerance: float = 1e-6
    gradient_step: float | FloatArray = DEFAULT_GRADIENT_STEP
    hessian_step: float | FloatArray = DEFAULT_HESSIAN_STEP
    two_probe_mixed_derivatives: bool = False
    hessian_from_gradient: bool = False
    typical_x: float | FloatArray = 1.0
    use_relative_step_size: bool = True
    first_derivative_stencil: FirstDerivativeStencil = "three-point"
    gradient_relative_points: tuple[int, ...] | None = None
    hessian_relative_points: tuple[int, ...] | None = None
    evaluation_batch_size: int | None = 1
    initial_radius: float = 1.0
    maximum_radius: float = 100.0
    minimum_radius: float = 1e-12
    acceptance_threshold: float = 0.1
    cg_tolerance: float = 0.1
    retain_derivatives: bool = True
    retain_derivative_records: bool = False
    history_stride: int = 1
    history_limit: int | None = None
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate radius ordering, derivative steps, and model-agreement controls.

        The method requires positive radii with minimum_radius <= initial_radius <=
        maximum_radius. The ordered radii bound trial movement.
        Acceptance and residual controls qualify the local model. The per-coordinate controls
        hold one scalar or one value per variable; the derivative functions check their length.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`TrustRegionOptions`.

        Returns
        -------
        None
            The method validates and initializes this TrustRegionOptions instance in place. It
            returns no value.

        Raises
        ------
        TypeError
            If integer controls, evaluation settings, a boolean switch, or stop_callback have
            incompatible types.
        ValueError
            If counts, radii, derivative steps, or acceptance controls violate their limits.
        """
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        for name in ("gradient_step", "hessian_step", "typical_x"):
            object.__setattr__(self, name, _positive_coordinate_control(getattr(self, name), name))
        for name in ("initial_radius", "maximum_radius", "minimum_radius"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not self.minimum_radius <= self.initial_radius <= self.maximum_radius:
            raise ValueError("initial_radius must lie between minimum_radius and maximum_radius.")
        if not np.isfinite(self.gradient_tolerance) or self.gradient_tolerance < 0.0:
            raise ValueError("gradient_tolerance must be finite and nonnegative.")
        if not 0.0 < self.acceptance_threshold < 0.25:
            raise ValueError("acceptance_threshold must lie strictly between zero and 0.25.")
        if not 0.0 < self.cg_tolerance < 1.0:
            raise ValueError("cg_tolerance must lie strictly between zero and one.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        for name in (
            "use_relative_step_size",
            "two_probe_mixed_derivatives",
            "hessian_from_gradient",
            "retain_derivatives",
            "retain_derivative_records",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        object.__setattr__(
            self,
            "first_derivative_stencil",
            parse_choice(
                self.first_derivative_stencil,
                ("three-point", "two-point"),
                name="first_derivative_stencil",
            ),
        )
        for name, minimum in (("gradient_relative_points", 2), ("hessian_relative_points", 3)):
            object.__setattr__(self, name, _relative_points(getattr(self, name), name, minimum))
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
        for name in ("two_probe_mixed_derivatives", "hessian_from_gradient"):
            if self.hessian_relative_points is not None and getattr(self, name):
                raise ValueError(f"hessian_relative_points conflicts with {name}=True.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TrustRegionIteration(GradientIteration):
    """Record one trust-region proposal, its model agreement, and the retained design.

    gradient and hessian belong to starting_point. trial_point describes the proposal; point is the
    retained endpoint. search_direction is the trial displacement ``trial_point - starting_point``,
    and step_size is one on acceptance or zero on rejection. After a rejected trial the design and
    the gradient do not change, so the next trial reuses the same Hessian: consecutive records then
    hold the same hessian. trust_radius generated the proposal; next_trust_radius follows the
    agreement test. predicted_reduction and actual_reduction describe the trial even after
    rejection. reduction_ratio is None when the model predicts no positive decrease. cg_stop_reason
    identifies conjugate gradient (CG) residual convergence, negative curvature, trust-boundary
    arrival, or the dimension budget. used_cauchy_step reports whether bounded negative-gradient
    motion gave the larger model decrease. trial_point holds held and reached coordinates exactly
    on their bounds, and search_direction is the displacement to that design.

    With ``TrustRegionOptions.retain_derivative_records=True``, ``gradient_record`` and
    ``hessian_record`` keep the finite-difference records of the derivatives that this iteration
    computed: both in the first iteration and in the first iteration after an accepted step.
    A rejected trial reuses the derivatives of its unchanged design, so the next record holds
    None for both. ``hessian_record`` is also None for a ``hessian_function`` or
    ``hessian_from_gradient`` Hessian. Its ``values[0, 0]`` equals ``hessian``.
    """

    hessian: FloatArray
    trial_point: FloatArray
    trial_objective_value: float
    trust_radius: float
    next_trust_radius: float
    predicted_reduction: float
    actual_reduction: float
    reduction_ratio: float | None
    step_accepted: bool
    cg_iterations: int
    cg_stop_reason: str
    used_cauchy_step: bool
    hessian_record: DerivativeResult | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TrustRegionResult(GradientOptimizationResult):
    """Result of :func:`trust_region` with the trust radius of its next trial.

    Attributes
    ----------
    final_radius : float
        Radius of the next trial: ``initial_radius`` when no trial completed, else
        ``next_trust_radius`` of the last completed trial, also after STOPPED and after the
        radius fell below ``minimum_radius``. A budget denial inside a trial keeps the radius of
        that trial, which is the radius of the next one. Independent of history retention.
        ``solve(..., return_best_feasible=True)`` keeps it, because the radius describes the
        trust region of the solver run at its own final design, as ``solver_status`` describes
        its termination.

    Notes
    -----
    A separate result type keeps the radius off :class:`GradientOptimizationResult`, where it
    would be a constant field for the line-search methods.
    """

    final_radius: float


@account_evaluations
def trust_region(
    problem: OptimizationProblem,
    *,
    options: TrustRegionOptions | None = None,
    gradient_function: GradientFunction | None = None,
    hessian_function: HessianFunction | None = None,
) -> TrustRegionResult:
    """Minimize a bounded scalar through Newton trust-region model trials.

    The method uses the supplied options or defaults and differentiates the complete
    ObjectiveEvaluator scalar. It solves the local model with truncated conjugate gradient (CG)
    and compares its step with a bounded Cauchy step. It accepts trials using the
    actual-to-predicted objective reduction. A rejected trial keeps the design and its gradient,
    so the next trial reuses the same Hessian with a smaller radius; a new Hessian is computed
    only after an accepted step. The method returns the retained design, counts, and trial and
    model history; subproblems counts CG solves. At the initial design and after each accepted
    trial, it reports CONVERGED when the projected-gradient infinity norm is at most
    ``options.gradient_tolerance * max(1, ||pg_0||_inf)``. This check establishes first-order
    stationarity rather than a global minimum. A radius below ``minimum_radius``, or remaining
    motion only within rounding of active bounds, gives NO_FEASIBLE_STEP. A budget denial gives
    MAX_EVALUATIONS at the last accepted design.

    The trust radius limits Euclidean step length. Conjugate gradient approximately solves the
    quadratic model through successive search directions. A Cauchy step minimizes that model along
    projected negative-gradient motion. The projected-gradient infinity norm measures the largest
    remaining bound-feasible first-order component.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous problem with one starting point; bounds can be finite or outward infinite.
    options : TrustRegionOptions | None
        Radius, stationarity, evaluation, retention, and stopping controls.
    gradient_function : GradientFunction | None
        Optional ``(scalar, copied_point) -> gradient`` callback.
        The callback differentiates the complete evaluator scalar, including configured
        scalarization and constraint terms. It returns one finite real component per
        variable; the method flattens the result to shape ``(n_variables,)``.
    hessian_function : HessianFunction | None
        Optional ``(scalar, copied_point) -> Hessian`` callback. Numerical derivatives
        are bound-aware. Analytic derivatives must differentiate the complete
        evaluator scalar. The callback returns a finite real matrix with shape
        ``(n_variables, n_variables)``. The solver accepts an asymmetry ``max|H - H.T|`` up to
        ``1e-8 * max|H|``, the rounding of mixed second derivatives evaluated in floating point.
        It uses the symmetric part ``0.5 * H + 0.5 * H.T``. A larger asymmetry raises
        ``ValueError``.

    Returns
    -------
    TrustRegionResult
        Accepted point, evaluator value, exact evaluation accounting, and
        read-only model/acceptance history. ``subproblems`` counts CG solves, one per trial.
        ``hessian`` counts Hessian evaluations: the first one and one after each accepted step
        that does not stop the run. When the budget denies the initial evaluation, the result
        holds the initial design with a NaN objective and MAX_EVALUATIONS.
        ``final_radius`` is the radius of the next trial, and ``projected_gradient_norm`` the
        stationarity measure at ``point`` (None after an accepted trial that the stop callback
        ended before the new gradient).

    Raises
    ------
    ValueError
        A derivative callback returns an invalid value, or ``options.hessian_from_gradient`` is
        set without ``gradient_function`` or together with ``hessian_function``.
    """
    options = TrustRegionOptions() if options is None else options
    if options.hessian_from_gradient and (
        gradient_function is None or hessian_function is not None
    ):
        raise ValueError(
            "hessian_from_gradient requires gradient_function and no hessian_function."
        )
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    current = _single_initial_point(problem)
    initial_point = current.copy()
    initial_value = current_value = float("nan")
    current_record: ObjectiveEvaluation | None = None
    radius = options.initial_radius
    history: list[TrustRegionIteration] = []
    gradient_count = hessian_count = cg_solves = 0
    completed_iterations = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    gradient: FloatArray | None = None
    # The record of the gradient that the next iteration record describes; a rejected trial
    # reuses the gradient of its unchanged design, so its record holds None.
    gradient_record: DerivativeResult | None = None
    stationarity_scale = 1.0
    # Projected-gradient norm at the current design; None after a move without a new gradient.
    final_norm: float | None = None
    # The Hessian belongs to the current design. A rejected trial keeps the design, so the
    # next trial reuses this matrix; an accepted step clears it.
    hessian: FloatArray | None = None
    lower, upper = problem.bounds.lower, problem.bounds.upper

    try:
        current_value, current_record = _evaluate_design(evaluator, current, True)
        initial_value = current_value
        for iteration in range(1, options.max_iterations + 1):
            # Differentiate at the initial design. Later trials use the gradient of the last
            # accepted design.
            if gradient is None:
                gradient, gradient_record = _gradient(
                    evaluator.scalar,
                    current,
                    options.gradient_step,
                    gradient_function,
                    problem.bounds,
                    value_at_point=current_value,
                    typical_x=options.typical_x,
                    objective_rows=evaluator.values,
                    stencil=options.first_derivative_stencil,
                    relative_points=options.gradient_relative_points,
                    use_relative_step_size=options.use_relative_step_size,
                    evaluation_batch_size=options.evaluation_batch_size,
                    retain_record=options.retain_derivative_records,
                )
                gradient_count += 1
                # Converge at first-order stationarity: a small projected gradient.
                projected, _ = _projected_gradient(gradient, current, problem.bounds)
                stationarity = float(np.linalg.norm(projected, ord=np.inf))
                final_norm = stationarity
                stationarity_scale = max(1.0, stationarity)
                if stationarity <= options.gradient_tolerance * stationarity_scale:
                    status = OptimizationStatus.CONVERGED
                    message = _stationarity_message(
                        stationarity, options.gradient_tolerance * stationarity_scale
                    )
                    break

            # Only a newly computed Hessian has a record in this iteration.
            hessian_record: DerivativeResult | None = None
            if hessian is None and options.hessian_from_gradient:
                assert gradient_function is not None
                hessian, gradient_calls = _gradient_difference_hessian(
                    evaluator.scalar,
                    current,
                    gradient,
                    gradient_function,
                    options.gradient_step,
                    options.typical_x,
                    problem.bounds,
                    use_relative_step_size=options.use_relative_step_size,
                )
                gradient_count += gradient_calls
                hessian_count += 1
            if hessian is None:
                if hessian_function is None:
                    _, hessian, hessian_record = _objective_hessian(
                        evaluator.scalar,
                        evaluator.values,
                        current,
                        options.hessian_step,
                        problem.bounds,
                        value_at_point=current_value,
                        typical_x=options.typical_x,
                        relative_points=options.hessian_relative_points,
                        use_relative_step_size=options.use_relative_step_size,
                        evaluation_batch_size=options.evaluation_batch_size,
                        two_probe_mixed=options.two_probe_mixed_derivatives,
                        with_gradient=False,
                        retain_record=options.retain_derivative_records,
                    )
                else:
                    hessian = as_float_array(
                        hessian_function(evaluator.scalar, current.copy()),
                        name="hessian_function",
                    )
                hessian_count += 1
                if hessian.shape != (current.size, current.size) or not np.all(
                    np.isfinite(hessian)
                ):
                    raise ValueError(
                        "hessian_function must return a finite square variable matrix."
                    )
                # A Hessian is symmetric: accept rounding-level asymmetry and use the symmetric
                # part. Halving before the addition keeps every finite entry finite.
                with np.errstate(over="ignore", invalid="ignore"):
                    asymmetry = float(np.max(np.abs(hessian - hessian.T)))
                if not asymmetry <= 1e-8 * float(np.max(np.abs(hessian))):
                    raise ValueError("hessian_function must return a symmetric matrix.")
                hessian = 0.5 * hessian + 0.5 * hessian.T

            # Hold a coordinate at a bound, or within a relative rounding band of it, whose
            # negative gradient points out of the box. A coordinate one floating-point step
            # inside a bound must not limit the motion of the other coordinates.
            # An infinite bound has no band, so its magnitude does not enter the band width.
            bound_roundoff = 8.0 * np.finfo(np.float64).eps
            finite_lower, finite_upper = np.isfinite(lower), np.isfinite(upper)
            lower_band = bound_roundoff * np.maximum(
                np.abs(current), np.where(finite_lower, np.abs(lower), 0.0)
            )
            upper_band = bound_roundoff * np.maximum(
                np.abs(current), np.where(finite_upper, np.abs(upper), 0.0)
            )
            near_lower = finite_lower & (current <= lower + lower_band)
            near_upper = finite_upper & (current >= upper - upper_band)
            held_lower = near_lower & (gradient > 0.0)
            held_upper = near_upper & (gradient < 0.0)
            # Solve on coordinates where the negative gradient permits movement inside the box.
            free = ~(held_lower | held_upper | (lower == upper))
            residual = gradient.copy()
            residual[~free] = 0.0
            projected_gradient = residual.copy()
            if not np.any(projected_gradient):
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = "Only roundoff-sized bound motion remains before stationarity."
                break
            direction = -residual
            displacement = np.zeros_like(current)
            cg_solves += 1
            residual_squared = float(residual @ residual)
            residual_target = options.cg_tolerance * np.sqrt(residual_squared)
            cg_stop_reason = "dimension_limit"
            cg_iterations = 0
            for cg_iteration in range(1, int(np.count_nonzero(free)) + 1):
                cg_iterations = cg_iteration
                hessian_direction = hessian @ direction
                hessian_direction[~free] = 0.0
                curvature = float(direction @ hessian_direction)
                direction_squared = float(direction @ direction)
                cross = float(displacement @ direction)
                # Use the positive root of ||p + tau*d||^2 = radius^2 to reach the trust-region
                # boundary.
                discriminant = cross**2 + direction_squared * max(
                    0.0, radius**2 - float(displacement @ displacement)
                )
                boundary_length = (-cross + np.sqrt(discriminant)) / direction_squared
                if curvature <= 0.0:
                    displacement = displacement + boundary_length * direction
                    cg_stop_reason = "negative_curvature"
                    break
                step_length = residual_squared / curvature
                if step_length >= boundary_length:
                    displacement = displacement + boundary_length * direction
                    cg_stop_reason = "trust_boundary"
                    break
                displacement = displacement + step_length * direction
                residual = residual + step_length * hessian_direction
                next_residual_squared = float(residual @ residual)
                if np.sqrt(next_residual_squared) <= residual_target:
                    cg_stop_reason = "residual_tolerance"
                    break
                direction = -residual + (next_residual_squared / residual_squared) * direction
                residual_squared = next_residual_squared

            # Truncation satisfies bounds but can reduce the predicted improvement.
            # Compare the projected-gradient Cauchy candidate to retain a model decrease.
            box_fraction = min(1.0, float(problem.bounds.maximum_step(current, displacement)[0]))
            displacement = box_fraction * displacement
            cauchy_direction = -projected_gradient
            cauchy_norm = float(np.linalg.norm(cauchy_direction))
            cauchy_length = min(
                radius / cauchy_norm,
                float(problem.bounds.maximum_step(current, cauchy_direction)[0]),
            )
            cauchy_curvature = float(cauchy_direction @ hessian @ cauchy_direction)
            if cauchy_curvature > 0.0:
                cauchy_length = min(
                    cauchy_length,
                    float(projected_gradient @ projected_gradient) / cauchy_curvature,
                )
            cauchy_step = cauchy_length * cauchy_direction
            predicted_reduction = -float(
                gradient @ displacement + displacement @ hessian @ displacement / 2
            )
            cauchy_reduction = -float(
                gradient @ cauchy_step + cauchy_step @ hessian @ cauchy_step / 2
            )
            used_cauchy_step = cauchy_reduction > predicted_reduction
            if used_cauchy_step:
                displacement = cauchy_step
            # Clip the trial to the box and place reached coordinates exactly on their bounds
            # Held coordinates move onto their bounds too, so the next stationarity test
            # finds them blocked.
            trial_point = _bounded_step_point(current, 1.0, displacement, problem.bounds)
            trial_point[held_lower] = lower[held_lower]
            trial_point[held_upper] = upper[held_upper]
            displacement = trial_point - current
            predicted_reduction = -float(
                gradient @ displacement + displacement @ hessian @ displacement / 2
            )
            trial_value, trial_record = _evaluate_design(evaluator, trial_point, True)
            actual_reduction = current_value - trial_value
            ratio = actual_reduction / predicted_reduction if predicted_reduction > 0.0 else None
            accepted = ratio is not None and ratio > options.acceptance_threshold
            next_radius = radius
            if ratio is None or ratio < 0.25:
                next_radius = radius * 0.25
            elif ratio > 0.75 and np.linalg.norm(displacement) >= 0.9 * radius:
                next_radius = min(2.0 * radius, options.maximum_radius)

            next_point = trial_point if accepted else current
            next_value = trial_value if accepted else current_value
            next_record = trial_record if accepted else current_record
            record = TrustRegionIteration(
                iteration=iteration,
                point=next_point,
                objective_value=next_value,
                evaluation=next_record,
                starting_point=current,
                gradient=gradient if options.retain_derivatives else np.empty(0),
                search_direction=displacement if options.retain_derivatives else np.empty(0),
                step_size=1.0 if accepted else 0.0,
                gradient_record=gradient_record,
                hessian=hessian if options.retain_derivatives else np.empty((0, 0)),
                hessian_record=hessian_record,
                trial_point=trial_point,
                trial_objective_value=trial_value,
                trust_radius=radius,
                next_trust_radius=next_radius,
                predicted_reduction=predicted_reduction,
                actual_reduction=actual_reduction,
                reduction_ratio=ratio,
                step_accepted=accepted,
                cg_iterations=cg_iterations,
                cg_stop_reason=cg_stop_reason,
                used_cauchy_step=used_cauchy_step,
            )
            history.append(record)
            _retain_history(history, options.history_stride, options.history_limit)
            completed_iterations = iteration
            current, current_value, current_record = next_point, next_value, next_record
            radius = next_radius
            gradient_record = None
            if accepted:
                final_norm = None
            if options.stop_callback is not None and options.stop_callback(record):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if accepted:
                # The design moved, so its gradient and Hessian must be computed again.
                hessian = None
                gradient, gradient_record = _gradient(
                    evaluator.scalar,
                    current,
                    options.gradient_step,
                    gradient_function,
                    problem.bounds,
                    value_at_point=current_value,
                    typical_x=options.typical_x,
                    objective_rows=evaluator.values,
                    stencil=options.first_derivative_stencil,
                    relative_points=options.gradient_relative_points,
                    use_relative_step_size=options.use_relative_step_size,
                    evaluation_batch_size=options.evaluation_batch_size,
                    retain_record=options.retain_derivative_records,
                )
                gradient_count += 1
                projected, _ = _projected_gradient(gradient, current, problem.bounds)
                stationarity = float(np.linalg.norm(projected, ord=np.inf))
                final_norm = stationarity
                if stationarity <= options.gradient_tolerance * stationarity_scale:
                    status = OptimizationStatus.CONVERGED
                    message = _stationarity_message(
                        stationarity, options.gradient_tolerance * stationarity_scale
                    )
                    break
            if radius < options.minimum_radius:
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = "Trust radius fell below minimum_radius before stationarity."
                break
    except EvaluationBudgetExceededError as error:
        # A budget stop is a normal termination at the last accepted design.
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)

    return TrustRegionResult(
        problem=problem,
        point=current,
        objective_value=current_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed_iterations,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
            gradient=gradient_count,
            hessian=hessian_count,
            subproblems=cg_solves,
        ),
        initial_point=initial_point,
        initial_objective_value=initial_value,
        history=tuple(history),
        projected_gradient_norm=final_norm,
        final_radius=radius,
    )


def _stationarity_message(stationarity: float, threshold: float) -> str:
    """Describe a passed stationarity test.

    Parameters
    ----------
    stationarity : float
        Infinity norm of the projected gradient.
    threshold : float
        ``gradient_tolerance * max(1, ||pg_0||_inf)``.

    Returns
    -------
    str
        Termination message.
    """
    return (
        f"Projected gradient norm {stationarity:.3g} is within "
        f"gradient_tolerance * max(1, initial norm) = {threshold:.3g}."
    )
