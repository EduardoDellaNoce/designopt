# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Sequential quadratic programming (SQP) with an l1 merit line search.

Each iteration solves a quadratic program (QP), the step model, with linearized constraints. It
then searches along the step with an l1 merit function and accepts the endpoint. The method
follows Nocedal and Wright, Numerical Optimization, and Boggs and Tolle (1995).

Step model
----------
The QP minimizes ``g @ s + 0.5 * s @ B @ s`` over the step s, subject to ``c + Jc @ s <= 0``,
``h + Jh @ s = 0``, and the bounds shifted to the current design. Here g is the objective
gradient, Jc and Jh are the constraint Jacobians, and B models the curvature of the objective or
of the Lagrangian ``L = f + lambda @ c + mu @ h``. The multipliers lambda and mu come from the QP
of the previous iteration. B is an explicit Hessian or a Powell-damped
Broyden-Fletcher-Goldfarb-Shanno (BFGS) secant update (:func:`damped_bfgs_hessian_update`). A
secant update fits B to the gradient change over the last displacement. For Lagrangian
curvature, both gradients of that pair use the newest multipliers, so the pair compares one
function at two designs. An outward
infinite bound gives a free step coordinate.

Curvature policy. The QP solver needs positive semidefinite curvature. The diagonal shift
symmetrizes B and adds the multiple of the identity matrix that raises its smallest eigenvalue to
a positive floor. When feasible, the positive definite step model has a unique step. Its
multipliers need not be unique. The shift adds ``shift * norm(s)**2 / 2`` to the model: it
penalizes long steps and changes the direction and the multipliers on a nonconvex problem. Zero
or weak curvature is also lifted to the floor, so a zero Hessian gives a strongly regularized,
bound-limited step instead of a linear-program vertex step. The shift changes only the step
model, not the BFGS matrix of the next update.

Merit search
------------
The line search minimizes the l1 merit ``f + w @ max(c, 0) + v @ abs(h)``. An exact penalty
needs weights strictly above the absolute multipliers. The first weights are
``abs(lambda) + max(1, abs(lambda))``, and later weights are ``max(w_new, 0.5 * (w_old + w_new))``.
The margin ``max(1, abs(lambda))`` also penalizes a violated constraint whose current multiplier
is zero, so a constraint-restoring direction decreases the merit. The records keep the evaluator
scalar, not the merit.

The search receives the known merit of the current design and the design bounds. The bounds keep
every trial inside the callback domain, also under the rounding of ``x + t * d``. A QP step that
passes a bound by the QP tolerance is first clipped to that bound; otherwise its rounding-level
outward component would limit the line to step zero and reject a useful step.

A rejected merit search keeps the current design and stops the run with NO_FEASIBLE_STEP. Only a
rejected search whose last rejected trial is the zero step can still converge, when the stopping
rule passes at the unchanged feasible design.

Zero steps and failures
-----------------------
A QP step below the subproblem accuracy is a zero step: every coordinate lies within its
rounding scale (:func:`is_negligible_step`) or within ``10 * tolerance * width``, with the QP
tolerance and the finite bound width of the coordinate (1 for an infinite width). The stopping
rule then decides at the unchanged design, and a zero step that does not converge stops the run.
This removes roundoff from the stop decision: two algebraically equal constraint formulations
give the same status. The tradeoff is that a true step below the subproblem accuracy is not
taken.

A failed QP stops the run at the last accepted design. An INFEASIBLE QP gives NO_FEASIBLE_STEP:
the linearization has no feasible step, which does not prove that the nonlinear problem is
infeasible. Every other QP status gives NUMERICAL_ERROR, because a QP iteration limit or an
unbounded QP model is not an SQP budget stop or an unbounded objective.

When the stopping rule passes at a feasible design, the final stationarity check of
:mod:`designoptpy.point.methods.constrained` verifies the claim. Local models and derivative
accuracy limit the convergence conclusions.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem, NonlinearConstraints
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
...     constraints=NonlinearConstraints(inequality=lambda points: points[:, :1]-0.5),
... )
>>> from designoptpy.point import sequential_quadratic_programming, SqpOptions
>>> result = sequential_quadratic_programming(problem, options=SqpOptions(max_iterations=20))
>>> bool(result.objective_value < 1.0)
True
>>> bool(result.final_constraints.feasible(1e-4)[0])
True
>>> first_step_residuals = result.history[0].constraints
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, fields
from functools import partial
from typing import Literal

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.differentiation import (
    BfgsUpdateRecord,
    DerivativePolicy,
    damped_bfgs_hessian_update,
    is_negligible_step,
)
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.line_search import (
    BacktrackingOptions,
    GoldenSectionOptions,
    backtracking_search,
    golden_section_search,
)
from designoptpy.point.methods._gradient import (
    GradientFunction,
    MeritLineSearch,
    _budget_message,
    _gradient,
    _objective_hessian,
    _single_initial_point,
    _validated_line_search,
)
from designoptpy.point.methods.active_set import (
    ActiveSetOptions,
    QuadraticProgrammingResult,
    solve_quadratic_program,
)
from designoptpy.point.methods.constrained import (
    ConstraintEvaluator,
    JacobianFunction,
    StationarityOptions,
    _constrained_has_converged,
    _constrained_result,
    _jacobians,
    _objective_evaluator,
    _objective_observation,
    _required_constraints,
)
from designoptpy.point.problem import (
    Bounds,
    ConstraintValues,
    OptimizationProblem,
    _normalize_real_fields,
)
from designoptpy.point.program_models import QuadraticProgram
from designoptpy.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    ConstraintLinearization,
    ConvergenceFunction,
    EvaluationBudgetExceededError,
    LineSearchResult,
    ObjectiveEvaluation,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class SqpOptions(ImmutableArrayRecord):
    """Options of :func:`sequential_quadratic_programming`.

    Attributes
    ----------
    derivative_policy : DerivativePolicy, default=DerivativePolicy()
        Steps, step mode, stencils, and row cap of the finite-difference gradients, Jacobians, and
        Hessians. The final stationarity check always uses the nominal three-point stencil.
    stationarity : StationarityOptions | None, default=StationarityOptions()
        Options of the final stationarity check; None skips the check.
    retain_derivative_records : bool, default=False
        True stores in each record the finite-difference records of the objective gradient
        (``gradient_record``), of the stacked constraint Jacobian (``constraint_jacobian_record``),
        and of the Hessian (``hessian_record``). Tradeoff: a gradient or Jacobian record holds
        about ``2 n`` rows and a Hessian record about ``2 n**2`` rows of n coordinates per
        iteration; the iterates, counts, and statuses do not change.
    history_stride : int, default=1
        Keep the first, the latest, and every ``history_stride``-th record, at least 1.
    history_limit : int | None, default=None
        Keep only this many of the most recent records, at least 0; 0 keeps none. None keeps all.
        ``n_iterations`` and the counts include every iteration, and ``stop_callback`` receives
        every record.
    retain_evaluations : bool, default=True
        True stores in each record's ``evaluation`` the :class:`ObjectiveEvaluation` of its point,
        from the objective call that gave ``objective_value``, at no extra row cost. False stores
        None.
    retain_derivatives : bool, default=True
        True stores in each record's ``linearization`` the objective gradient and the constraint
        Jacobians of the iteration, and in ``curvature_matrix`` the matrix B before the shift:
        about ``n + n * (m + p) + n * n`` numbers for n variables, m inequality residuals, and p
        equality residuals. False stores None in both fields.
    max_iterations : int, default=100
        Largest number of iterations, at least 0.
    tolerance : float, default=1e-6
        Absolute objective-change tolerance of the default stopping rule, finite and at least 0.
    objective_relative_tolerance : float, default=0.0
        Relative partner of ``tolerance``, finite and at least 0; see
        :func:`~designoptpy.point.objective_change_within_tolerance`. A custom
        ``convergence_function`` receives only ``tolerance``.
    use_lagrangian_quadratic_formulation : bool, default=True
        True models the curvature of the Lagrangian, with the constraint curvature; False models
        the curvature of the objective alone.
    use_bfgs : bool, default=False
        True updates B with :func:`damped_bfgs_hessian_update` once per iteration, starting from
        the identity matrix. False computes a new Hessian in every iteration (finite differences or
        ``hessian_function``).
    curvature_policy : {'diagonal-shift', 'strict'}, default="diagonal-shift"
        ``'diagonal-shift'`` applies the diagonal shift of the module docstring. ``'strict'``
        passes B unchanged, so indefinite curvature raises ValueError in :class:`QuadraticProgram`
        instead of a silent model change.
    minimum_subproblem_curvature : float, default=1e-8
        Curvature floor of the diagonal shift, finite and positive, in Hessian units. The floor is
        ``max(minimum_subproblem_curvature, 100 * spacing(max|B|))``, so it also allows for
        rounding at the matrix scale.
    normalize_direction : bool, default=False
        True scales the search direction to unit norm before the line search.
    initial_inequality_multipliers, initial_equality_multipliers : FloatArray | None, default=None
        Starting multipliers: a finite scalar for every residual, or one value per residual. None
        starts at zero. They weight the Lagrangian Hessian of the first iteration only, so they
        need ``use_bfgs=False`` and ``use_lagrangian_quadratic_formulation=True``.
    reuse_final_derivatives : bool, default=True
        True lets the final stationarity check reuse the derivatives of the last iteration when the
        run ends at exactly that design, for example after a zero step. The check then costs no
        derivative rows, so under an evaluation budget it can complete where a new estimate would
        not. The reuse applies only with ``first_derivative_stencil="three-point"`` and without
        ``gradient_relative_points`` and ``jacobian_relative_points``, the stencils of the check.
        It assumes a deterministic model; set False for a model that can change between calls.
    line_search_options : GoldenSectionOptions | BacktrackingOptions, default=GoldenSectionOptions()
        Merit line search; the type selects it. Golden-section search brackets and sections the
        line, with about nine or more merit samples per iteration. Backtracking is an Armijo
        search from the unit step: it accepts the first trial t with
        ``merit(x + t * d) <= merit(x) + c * t * D``, often after one to three samples. D is the
        one-sided directional derivative of the merit, computed from values that the iteration
        already holds, so it costs no model row. Tradeoff: Armijo accepts the first sufficient
        decrease and does not minimize along the line, so the steps, iteration counts, and statuses
        can differ from golden-section search.
    quadratic_program_options : ActiveSetOptions, default=ActiveSetOptions()
        Options of the default QP solver. Its ``tolerance`` also sets the zero-step accuracy
        ``10 * tolerance * width``.
    reuse_observations : bool, default=True
        True answers two requests from observations at exactly the same design. The accepted
        line-search endpoint reuses the objective value and residuals of the last merit trial when
        that trial is the endpoint; golden-section search evaluates its returned step last. The
        numerical Hessian stencil starts from the known objective, or from the Lagrangian of the
        known objective and residuals. Each reuse saves up to one objective row and one row per
        nonlinear constraint callback. The reuse assumes a deterministic model; set False for a
        model that can change between calls.
    stop_callback : StopCallback | None, default=None
        Called after each iteration. A True return stops the run with STOPPED.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain, or a multiplier seed is
        set with ``use_bfgs=True`` or ``use_lagrangian_quadratic_formulation=False``.
    """

    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)
    stationarity: StationarityOptions | None = field(default_factory=StationarityOptions)
    retain_derivative_records: bool = False
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = True
    retain_derivatives: bool = True
    max_iterations: int = 100
    tolerance: float = 1e-6
    objective_relative_tolerance: float = 0.0
    use_lagrangian_quadratic_formulation: bool = True
    use_bfgs: bool = False
    curvature_policy: Literal["diagonal-shift", "strict"] = "diagonal-shift"
    minimum_subproblem_curvature: float = 1e-8
    normalize_direction: bool = False
    initial_inequality_multipliers: FloatArray | None = None
    initial_equality_multipliers: FloatArray | None = None
    reuse_final_derivatives: bool = True
    line_search_options: GoldenSectionOptions | BacktrackingOptions = field(
        default_factory=GoldenSectionOptions
    )
    quadratic_program_options: ActiveSetOptions = field(default_factory=ActiveSetOptions)
    reuse_observations: bool = True
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate and normalize the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy")
        if self.stationarity is not None and not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions or None")
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if not isinstance(self.curvature_policy, str):
            raise TypeError("curvature_policy must be 'diagonal-shift' or 'strict'.")
        object.__setattr__(
            self,
            "curvature_policy",
            parse_choice(
                self.curvature_policy, ("diagonal-shift", "strict"), name="curvature_policy"
            ),
        )
        if (
            not np.isfinite(self.minimum_subproblem_curvature)
            or self.minimum_subproblem_curvature <= 0.0
        ):
            raise ValueError("minimum_subproblem_curvature must be finite and positive.")
        if self.tolerance < 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and nonnegative.")
        if self.objective_relative_tolerance < 0.0 or not np.isfinite(
            self.objective_relative_tolerance
        ):
            raise ValueError("objective_relative_tolerance must be finite and nonnegative.")
        for name in (
            "use_lagrangian_quadratic_formulation",
            "use_bfgs",
            "normalize_direction",
            "reuse_final_derivatives",
            "reuse_observations",
            "retain_derivative_records",
            "retain_evaluations",
            "retain_derivatives",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        for name in ("initial_inequality_multipliers", "initial_equality_multipliers"):
            value = getattr(self, name)
            if value is not None:
                array = as_float_array(value, name=name)
                if array.ndim > 1 or not np.all(np.isfinite(array)):
                    raise ValueError(f"{name} must be a finite scalar or vector.")
                # Only a computed Lagrangian Hessian reads the seeds: the first BFGS iteration
                # makes no update, and the objective-only Hessian has no multipliers.
                if self.use_bfgs or not self.use_lagrangian_quadratic_formulation:
                    raise ValueError(
                        f"{name} needs use_bfgs=False and "
                        "use_lagrangian_quadratic_formulation=True."
                    )
        if not isinstance(self.line_search_options, (GoldenSectionOptions, BacktrackingOptions)):
            raise TypeError(
                "line_search_options must be GoldenSectionOptions or BacktrackingOptions."
            )
        if not isinstance(self.quadratic_program_options, ActiveSetOptions):
            raise TypeError("quadratic_program_options must be ActiveSetOptions.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SqpIteration(ConstrainedIteration):
    """One SQP iteration.

    ``point``, ``objective_value``, and ``constraints`` describe the design after the iteration:
    the accepted line-search endpoint, or the unchanged design after a zero step or a rejected
    search.

    Attributes
    ----------
    starting_point : FloatArray
        Design before the iteration, shape (n_variables,).
    search_direction : FloatArray
        Search direction from the QP step, shape (n_variables,); zero for a zero step.
    step_size : float
        Applied multiple of ``search_direction``; 0 after a zero step or a rejected search.
    line_search : LineSearchResult | None
        Merit search along the direction; None for a zero step.
    curvature_shift : float
        Diagonal shift added to B; 0 with ``curvature_policy='strict'``.
    bfgs_update : BfgsUpdateRecord | None
        Damped BFGS update of this iteration; None without BFGS and in the first iteration.
    inequality_multipliers, equality_multipliers : FloatArray
        QP multipliers of the inequality and equality residuals.
    inequality_weights, equality_weights : FloatArray
        Merit weights of the line search, strictly above the absolute multipliers.
    gradient_record : DerivativeResult | None
        Finite-difference record of the objective gradient at ``starting_point``, with
        ``retain_derivative_records``; None otherwise and for ``gradient_function``. Its
        ``values[0, 0]`` is the gradient.
    constraint_jacobian_record : DerivativeResult | None
        Finite-difference record of the stacked constraint Jacobian at ``starting_point``, with
        ``retain_derivative_records``; None otherwise, for ``jacobian_function``, and without
        residuals. Its ``values[0]`` holds the inequality rows followed by the equality rows, and
        ``function_values`` the inequality residuals followed by the equality residuals of each
        evaluated design.
    hessian_record : DerivativeResult | None
        Finite-difference record of the objective or Lagrangian Hessian, with
        ``retain_derivative_records``; None otherwise, with ``use_bfgs=True``, and for
        ``hessian_function``. Its ``values[0, 0]`` is the Hessian.
    linearization : ConstraintLinearization | None
        Objective gradient and constraint Jacobians at ``starting_point``. None when
        ``SqpOptions.retain_derivatives`` is False.
    curvature_matrix : FloatArray | None
        The matrix B before the shift, shape (n_variables, n_variables). None when
        ``SqpOptions.retain_derivatives`` is False.
    """

    starting_point: FloatArray
    search_direction: FloatArray
    step_size: float
    line_search: LineSearchResult | None
    curvature_shift: float
    bfgs_update: BfgsUpdateRecord | None
    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    inequality_weights: FloatArray
    equality_weights: FloatArray
    gradient_record: DerivativeResult | None = None
    constraint_jacobian_record: DerivativeResult | None = None
    hessian_record: DerivativeResult | None = None
    linearization: ConstraintLinearization | None = None
    curvature_matrix: FloatArray | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SqpResult(ConstrainedOptimizationResult):
    """Result of :func:`sequential_quadratic_programming`.

    Attributes
    ----------
    curvature_modification_count : int
        Number of iterations whose matrix B received a positive diagonal shift.
    maximum_curvature_shift : float
        Largest diagonal shift of the run; 0 when no shift occurred.
    subproblem_failure : QuadraticProgrammingResult | None
        Result of the QP that failed and stopped the run, with its status, message, and active-set
        evidence; None when no QP failed. The run status is then NO_FEASIBLE_STEP for an
        INFEASIBLE QP and NUMERICAL_ERROR for every other QP status.
    """

    curvature_modification_count: int = 0
    maximum_curvature_shift: float = 0.0
    subproblem_failure: QuadraticProgrammingResult | None = None


QuadraticSubproblemSolver = Callable[[QuadraticProgram, FloatArray], QuadraticProgrammingResult]


@account_evaluations
def sequential_quadratic_programming(
    problem: OptimizationProblem,
    *,
    options: SqpOptions | None = None,
    gradient_function: GradientFunction | None = None,
    hessian_function: Callable[[Callable[[FloatArray], float], FloatArray], FloatArray]
    | None = None,
    jacobian_function: JacobianFunction | None = None,
    quadratic_solver: QuadraticSubproblemSolver | None = None,
    line_search_function: MeritLineSearch | None = None,
    convergence_function: ConvergenceFunction | None = None,
) -> SqpResult:
    """Minimize a constrained objective with SQP and an l1 merit line search.

    The module docstring explains the step model, the curvature policy, the merit search, and the
    zero-step and failure rules.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous initial design, finite or outward infinite bounds, and at least one
        constraint source.
    options : SqpOptions | None
        None uses ``SqpOptions()``.
    gradient_function : GradientFunction | None
        Analytic ``(scalar, point) -> gradient`` callback, one finite real component per variable.
        None uses finite differences.
    hessian_function : Callable[[Callable[[FloatArray], float], FloatArray], FloatArray] | None
        Analytic ``(scalar, point) -> Hessian`` callback, used when ``use_bfgs`` is False. The
        scalar is the objective or the Lagrangian, as ``use_lagrangian_quadratic_formulation``
        selects. It returns a finite matrix of shape (n_variables, n_variables), symmetric within
        ``max|H - H.T| <= 1e-8 * max|H|``, the rounding of mixed second derivatives. The method uses
        the symmetric part, as :func:`modified_newton` does. None uses finite differences.
    jacobian_function : JacobianFunction | None
        Analytic ``(problem, point) -> (inequality, equality)`` callback, one residual per row; an
        absent family has shape (0, n_variables). None uses finite differences.
    quadratic_solver : QuadraticSubproblemSolver | None
        QP solver ``(quadratic_program, initial_step) -> QuadraticProgrammingResult``. The program
        is in step coordinates and ``initial_step`` is zero. The result holds the step in
        ``point`` and the multiplier estimates. None uses :func:`solve_quadratic_program`.
    line_search_function : MeritLineSearch | None
        Custom merit search ``(merit, point, direction, maximum_step, *, starting_value,
        directional_derivative) -> LineSearchResult``. It receives the merit at the current design
        and its one-sided directional derivative, so it needs no evaluation for them. It must
        treat the designs as read-only and return a finite ``step_size`` in
        ``[0, maximum_step]``. ``converged=True`` accepts the step; ``converged=False`` rejects it,
        whatever ``step_size`` holds.
    convergence_function : ConvergenceFunction | None
        Stop rule ``(state) -> bool`` that replaces the objective-change rule. The
        :class:`~designoptpy.point.ConvergenceState` holds the iteration (from 1), the design after
        the iteration in ``point`` and before it in ``starting_point`` (equal after a zero step),
        their evaluator scalars, ``options.tolerance``, and the residuals at ``point``.

    Returns
    -------
    SqpResult
        Final design with its objective and residuals, the :class:`SqpIteration` records, the
        counts, and the curvature-shift summary. The status is CONVERGED when the stopping rule
        and feasibility hold and the stationarity check passes, and STALLED when only the check
        fails. NO_FEASIBLE_STEP means a rejected merit search, an infeasible QP, or a zero step
        whose stopping rule fails. INFEASIBLE means a zero step whose stopping rule passed at an
        infeasible design. NUMERICAL_ERROR means that a QP failed with another status. The other
        statuses are STOPPED, MAX_ITERATIONS, and MAX_EVALUATIONS; budget stops follow
        :mod:`designoptpy.point.methods.constrained`.

    Raises
    ------
    ValueError
        A Hessian or Jacobian is not a finite matrix of the right shape, a ``hessian_function``
        result is not symmetric within rounding, the diagonal shift is not finite, or
        ``curvature_policy='strict'`` meets indefinite curvature.
    FloatingPointError
        A damped BFGS update gives a nonfinite matrix.
    """

    options = SqpOptions() if options is None else options
    constraints = _required_constraints(problem)
    evaluator = _objective_evaluator(problem)
    current = _single_initial_point(problem)
    # Evaluate the start: the objective batch, then the constraint batch.
    initial_objective_value = float("nan")
    try:
        initial_objective_value, current_evaluation = _objective_observation(
            evaluator, current, options.retain_evaluations
        )
        current_constraints = constraints(current)
    except EvaluationBudgetExceededError as error:
        # The start has no complete evaluation, so no step is taken. A denied objective batch
        # leaves the objective NaN. A denied constraint batch keeps the observed objective,
        # because the budget already charged that row; the residuals stay unavailable.
        unevaluated = _constrained_result(
            problem,
            current,
            initial_objective_value,
            initial_objective_value,
            None,
            [],
            OptimizationStatus.MAX_EVALUATIONS,
            _budget_message(error),
            evaluator,
            n_iterations=0,
        )
        return SqpResult(
            **{
                item.name: getattr(unevaluated, item.name)
                for item in fields(unevaluated)
                if item.init
            }
        )
    current_objective_value = initial_objective_value
    dimension = problem.bounds.dimension
    # The quadratic solver scales each step coordinate by its finite bound width.
    width = problem.bounds.width
    step_scale = np.where(np.isfinite(width) & (width > 0.0), width, 1.0)
    hessian = np.eye(dimension)
    # Objective gradient and constraint Jacobians at the previous design. The BFGS update
    # combines them with the current multipliers instead of differentiating there again.
    previous_derivatives: tuple[FloatArray, FloatArray, FloatArray] | None = None
    previous_point: FloatArray | None = None
    history: list[ConstrainedIteration] = []
    completed_iterations = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    inequality_multipliers = _initial_multipliers(
        options.initial_inequality_multipliers,
        current_constraints.inequality.shape[1],
        "initial_inequality_multipliers",
    )
    equality_multipliers = _initial_multipliers(
        options.initial_equality_multipliers,
        current_constraints.equality.shape[1],
        "initial_equality_multipliers",
    )
    inequality_weights = np.abs(inequality_multipliers)
    equality_weights = np.abs(equality_multipliers)
    initial_gradient: FloatArray | None = None
    curvature_modification_count = 0
    maximum_curvature_shift = 0.0
    subproblem_failure: QuadraticProgrammingResult | None = None
    try:
        for iteration in range(1, options.max_iterations + 1):
            # 1. Estimate the objective gradient and the constraint Jacobians.
            policy = options.derivative_policy
            gradient, gradient_record = _gradient(
                evaluator.scalar,
                current,
                policy.gradient_step,
                gradient_function,
                problem.bounds,
                value_at_point=current_objective_value,
                typical_x=policy.typical_x,
                objective_rows=evaluator.values,
                stencil=policy.first_derivative_stencil,
                relative_points=policy.gradient_relative_points,
                use_relative_step_size=policy.use_relative_step_size,
                evaluation_batch_size=policy.evaluation_batch_size,
                retain_record=options.retain_derivative_records,
            )
            evaluator.gradient_evaluations += 1
            if initial_gradient is None:
                initial_gradient = gradient.copy()
            # The residuals of the current design are the base value of the Jacobian stencil.
            inequality_jacobian, equality_jacobian, constraint_jacobian_record = _jacobians(
                problem,
                current,
                current_constraints,
                jacobian_function,
                policy,
                policy.first_derivative_stencil,
                relative_points=policy.jacobian_relative_points,
                retain_record=options.retain_derivative_records,
            )

            # 2. Form the objective or Lagrangian curvature matrix.
            update_gradient = gradient.copy()
            if options.use_lagrangian_quadratic_formulation:
                update_gradient += inequality_jacobian.T @ inequality_multipliers
                update_gradient += equality_jacobian.T @ equality_multipliers
            bfgs_update: BfgsUpdateRecord | None = None
            hessian_record: DerivativeResult | None = None
            if options.use_bfgs:
                if previous_derivatives is not None and previous_point is not None:
                    # The secant pair compares one function at two designs. With the Lagrangian
                    # formulation that function uses the newest multipliers at both designs, so
                    # combine the stored previous derivatives with the current multipliers.
                    previous_objective_gradient, previous_inequality, previous_equality = (
                        previous_derivatives
                    )
                    previous_gradient = previous_objective_gradient.copy()
                    if options.use_lagrangian_quadratic_formulation:
                        previous_gradient += previous_inequality.T @ inequality_multipliers
                        previous_gradient += previous_equality.T @ equality_multipliers
                    hessian, bfgs_update = damped_bfgs_hessian_update(
                        hessian,
                        current - previous_point,
                        update_gradient - previous_gradient,
                    )
            else:
                # Zero multipliers make the Lagrangian equal to the objective.
                # The objective scalar then gives the same Hessian without constraint rows.
                hessian_objective = evaluator.scalar
                hessian_rows = evaluator.values
                # The stencil center is the current design, whose objective the loop holds.
                center_value = current_objective_value
                if options.use_lagrangian_quadratic_formulation and (
                    np.any(inequality_multipliers) or np.any(equality_multipliers)
                ):
                    hessian_objective = partial(
                        _lagrangian_value,
                        evaluator=evaluator,
                        constraints=constraints,
                        inequality_multipliers=inequality_multipliers.copy(),
                        equality_multipliers=equality_multipliers.copy(),
                    )
                    hessian_rows = partial(
                        _lagrangian_values,
                        evaluator=evaluator,
                        constraints=constraints,
                        inequality_multipliers=inequality_multipliers.copy(),
                        equality_multipliers=equality_multipliers.copy(),
                    )
                    center_value = _lagrangian_from_values(
                        current_objective_value,
                        current_constraints,
                        inequality_multipliers,
                        equality_multipliers,
                    )
                if hessian_function is None:
                    _, hessian, hessian_record = _objective_hessian(
                        hessian_objective,
                        hessian_rows,
                        current,
                        policy.hessian_step,
                        problem.bounds,
                        value_at_point=center_value if options.reuse_observations else None,
                        typical_x=policy.typical_x,
                        relative_points=policy.hessian_relative_points,
                        use_relative_step_size=policy.use_relative_step_size,
                        evaluation_batch_size=policy.evaluation_batch_size,
                        two_probe_mixed=policy.two_probe_mixed_derivatives,
                        with_gradient=False,
                        retain_record=options.retain_derivative_records,
                    )
                else:
                    hessian = as_float_array(
                        hessian_function(hessian_objective, current.copy()),
                        name="hessian_function",
                    )
                evaluator.hessian_evaluations += 1
                if hessian.shape != (dimension, dimension) or not np.all(np.isfinite(hessian)):
                    raise ValueError(
                        "hessian_function must return a finite square variable matrix."
                    )
                if hessian_function is not None:
                    # A Hessian is symmetric: accept rounding-level asymmetry and use the symmetric
                    # part, as in modified_newton.
                    with np.errstate(over="ignore", invalid="ignore"):
                        asymmetry = float(np.max(np.abs(hessian - hessian.T)))
                    if not asymmetry <= 1e-8 * float(np.max(np.abs(hessian))):
                        raise ValueError("hessian_function must return a symmetric matrix.")
                    hessian = 0.5 * hessian + 0.5 * hessian.T

            # The record keeps read-only copies of the linearization and of the matrix before
            # the shift.
            linearization = (
                ConstraintLinearization(
                    point=current,
                    objective_gradient=gradient,
                    inequality_jacobian=inequality_jacobian,
                    equality_jacobian=equality_jacobian,
                )
                if options.retain_derivatives
                else None
            )
            curvature_matrix = hessian if options.retain_derivatives else None
            # 3. Apply the curvature policy. The shift changes only the local step model, not the
            # BFGS matrix that the next update starts from.
            quadratic_matrix = hessian
            curvature_shift = 0.0
            if options.curvature_policy == "diagonal-shift":
                quadratic_matrix, curvature_shift = _shift_curvature(
                    hessian, options.minimum_subproblem_curvature
                )
                curvature_modification_count += int(curvature_shift > 0.0)
                maximum_curvature_shift = max(maximum_curvature_shift, curvature_shift)

            # 4. Solve the quadratic step model with linearized constraints c + J d <= 0 and
            # h + J d = 0.
            qp = QuadraticProgram(
                quadratic=0.5 * quadratic_matrix,
                linear=gradient,
                constant=current_objective_value,
                bounds=Bounds(problem.bounds.lower - current, problem.bounds.upper - current),
                inequality_matrix=inequality_jacobian,
                inequality_rhs=-current_constraints.inequality.reshape(-1),
                equality_matrix=equality_jacobian,
                equality_rhs=-current_constraints.equality.reshape(-1),
            )
            evaluator.subproblem_evaluations += 1
            qp_result = (
                solve_quadratic_program(
                    qp, np.zeros(dimension), options=options.quadratic_program_options
                )
                if quadratic_solver is None
                else quadratic_solver(qp, np.zeros(dimension))
            )
            # 5. A failed subproblem keeps the last accepted design and stops. An infeasible
            # linearization has no step. Every other QP status, such as its iteration limit, is a
            # failure of the step computation, not an SQP budget stop or an unbounded objective.
            if not qp_result.success:
                status = (
                    OptimizationStatus.NO_FEASIBLE_STEP
                    if qp_result.status is OptimizationStatus.INFEASIBLE
                    else OptimizationStatus.NUMERICAL_ERROR
                )
                message = (
                    f"SQP subproblem failed at iteration {iteration}: "
                    f"{qp_result.status.value}: {qp_result.message}"
                )
                subproblem_failure = qp_result
                break
            # The QP checks its bounds within its tolerance. A rounding-level outward component
            # would limit the merit search to step zero, so clip the step to the box first.
            step = np.clip(qp_result.point, qp.bounds.lower, qp.bounds.upper)

            # Read the multipliers of the explicit constraints and set the merit weights. An exact
            # penalty needs weights strictly above the multipliers; the margin max(1, |lambda|)
            # also penalizes a violated constraint whose current multiplier is zero.
            inequality_multipliers = qp_result.inequality_multipliers[
                : current_constraints.inequality.shape[1]
            ].copy()
            equality_multipliers = qp_result.equality_multipliers.copy()
            inequality_penalty = np.abs(inequality_multipliers) + np.maximum(
                1.0, np.abs(inequality_multipliers)
            )
            equality_penalty = np.abs(equality_multipliers) + np.maximum(
                1.0, np.abs(equality_multipliers)
            )
            if iteration == 1:
                inequality_weights, equality_weights = inequality_penalty, equality_penalty
            else:
                inequality_weights = np.maximum(
                    inequality_penalty, 0.5 * (inequality_weights + inequality_penalty)
                )
                equality_weights = np.maximum(
                    equality_penalty, 0.5 * (equality_weights + equality_penalty)
                )

            # 6. A step below the subproblem accuracy is a zero step, and the stopping rule decides
            # at the unchanged design: every coordinate within its rounding scale, or within
            # 10 * tolerance * width with the QP tolerance and the coordinate's finite bound width
            # (one otherwise).
            negligible, norm, _ = is_negligible_step(step, np.vstack((current, current + step)))
            step_accuracy = 10.0 * options.quadratic_program_options.tolerance * step_scale
            zero_step = negligible or bool(np.all(np.abs(step) <= step_accuracy))
            search: LineSearchResult | None = None
            rejected = zero_rejection = False
            if zero_step:
                direction = np.zeros(dimension)
                step_size = 0.0
            else:
                # 7. Search along the direction with the merit function.
                direction = step / norm if options.normalize_direction else step
                maximum = norm if options.normalize_direction else 1.0
                merit = _MeritTrials(
                    evaluator,
                    constraints,
                    inequality_weights.copy(),
                    equality_weights.copy(),
                    options.retain_evaluations,
                )
                start_merit = _merit_from_values(
                    current_objective_value,
                    current_constraints,
                    inequality_weights,
                    equality_weights,
                )
                merit_slope = _merit_slope(
                    gradient,
                    inequality_jacobian,
                    equality_jacobian,
                    current_constraints,
                    inequality_weights,
                    equality_weights,
                    direction,
                )
                if line_search_function is not None:
                    search = line_search_function(
                        merit,
                        current,
                        direction,
                        maximum,
                        starting_value=start_merit,
                        directional_derivative=merit_slope,
                    )
                elif isinstance(options.line_search_options, BacktrackingOptions):
                    search = backtracking_search(
                        merit,
                        current,
                        direction,
                        maximum,
                        directional_derivative=merit_slope,
                        starting_value=start_merit,
                        bounds=problem.bounds,
                        options=options.line_search_options,
                    )
                else:
                    search = golden_section_search(
                        merit,
                        current,
                        direction,
                        maximum,
                        options=options.line_search_options,
                        starting_value=start_merit,
                        bounds=problem.bounds,
                    )
                search = _validated_line_search(search, maximum)
                # A rejected search keeps the design. A rejected zero step found no evaluated
                # step that lowers the merit, so the stopping rule may still decide.
                rejected = not search.converged
                rejected_trial = search.last_rejected_trial
                zero_rejection = (
                    rejected and rejected_trial is not None and (rejected_trial.step_size == 0.0)
                )
                step_size = 0.0 if rejected else search.step_size

            # 8. Update the design and apply the stopping rule; convergence also needs feasibility.
            if zero_step or rejected:
                candidate = current.copy()
                next_objective_value = current_objective_value
                next_evaluation = current_evaluation
                next_constraints = current_constraints
            else:
                candidate = problem.bounds.clip(current + step_size * direction)[0]
                # The merit search usually evaluated this endpoint last; reuse its observation.
                known = merit.observation_at(candidate) if options.reuse_observations else None
                if known is None:
                    next_objective_value, next_evaluation = _objective_observation(
                        evaluator, candidate, options.retain_evaluations
                    )
                    next_constraints = constraints(candidate)
                else:
                    next_objective_value, next_constraints, next_evaluation = known
            criterion_passed = _constrained_has_converged(
                current,
                candidate,
                current_objective_value,
                next_objective_value,
                next_constraints,
                iteration,
                options.tolerance,
                convergence_function,
                require_feasible=False,
                relative_tolerance=options.objective_relative_tolerance,
            )
            converged = (
                criterion_passed
                and bool(next_constraints.feasible()[0])
                and (not rejected or zero_rejection)
            )
            record = SqpIteration(
                iteration=iteration,
                point=candidate.copy(),
                objective_value=next_objective_value,
                evaluation=next_evaluation,
                constraints=next_constraints,
                starting_point=current.copy(),
                search_direction=direction.copy(),
                step_size=step_size,
                line_search=search,
                curvature_shift=curvature_shift,
                bfgs_update=bfgs_update,
                inequality_multipliers=inequality_multipliers.copy(),
                equality_multipliers=equality_multipliers.copy(),
                inequality_weights=inequality_weights.copy(),
                equality_weights=equality_weights.copy(),
                gradient_record=gradient_record,
                constraint_jacobian_record=constraint_jacobian_record,
                hessian_record=hessian_record,
                linearization=linearization,
                curvature_matrix=curvature_matrix,
            )
            history.append(record)
            completed_iterations = iteration
            previous_point = current
            # Store copies: a callback can return the same output buffer on every call, and the
            # next call would then overwrite the previous derivatives of the secant pair.
            previous_derivatives = (
                gradient.copy(),
                inequality_jacobian.copy(),
                equality_jacobian.copy(),
            )
            current, current_objective_value, current_constraints = (
                candidate,
                next_objective_value,
                next_constraints,
            )
            current_evaluation = next_evaluation
            _retain_history(history, options.history_stride, options.history_limit)
            # The callback sees every completed record, also when the history keeps none.
            if options.stop_callback is not None and options.stop_callback(record):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if converged:
                status = OptimizationStatus.CONVERGED
                message = "SQP objective and feasibility tolerances are satisfied."
                break
            if rejected:
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = "SQP line search rejected the step; the current design is kept."
                break
            if zero_step:
                # A zero step solves the step model at this design for every positive definite
                # curvature, so the next iteration would repeat it: stop.
                if criterion_passed:
                    status = OptimizationStatus.INFEASIBLE
                    message = (
                        "The SQP step is zero and the stopping rule passed, but the design is "
                        "infeasible."
                    )
                else:
                    status = OptimizationStatus.NO_FEASIBLE_STEP
                    message = "The SQP step is zero, and the stopping rule does not pass."
                break
    except EvaluationBudgetExceededError as error:
        # A budget stop keeps the last accepted design, its residuals, and its history.
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)
    result = _constrained_result(
        problem,
        current,
        current_objective_value,
        initial_objective_value,
        current_constraints,
        history,
        status,
        message,
        evaluator,
        n_iterations=completed_iterations,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
        derivative_policy=options.derivative_policy,
        stationarity=options.stationarity,
        initial_gradient=initial_gradient,
        known_derivatives=None
        if previous_point is None
        or previous_derivatives is None
        or not options.reuse_final_derivatives
        else (previous_point, *previous_derivatives),
    )
    return SqpResult(
        **{item.name: getattr(result, item.name) for item in fields(result) if item.init},
        curvature_modification_count=curvature_modification_count,
        maximum_curvature_shift=maximum_curvature_shift,
        subproblem_failure=subproblem_failure,
    )


def _shift_curvature(matrix: FloatArray, minimum_curvature: float) -> tuple[FloatArray, float]:
    """Shift the symmetrized matrix so that its smallest eigenvalue reaches the floor.

    The shift is ``max(0, floor - lambda_min)`` with
    ``floor = max(minimum_curvature, 100 * spacing(max|B|))``; the second term allows for the
    rounding of the eigenvalue at the matrix scale. The eigenvalue is computed on the matrix scaled
    by ``max|B|``, which keeps the computation in a well-scaled range.

    Parameters
    ----------
    matrix : FloatArray
        Square curvature matrix B, shape (n_variables, n_variables).
    minimum_curvature : float
        Floor, finite and positive, in Hessian units.

    Returns
    -------
    tuple[FloatArray, float]
        The shifted symmetric matrix and the shift, at least 0.

    Raises
    ------
    ValueError
        The symmetrized matrix, the shift, or the shifted matrix is not finite.
    """
    symmetric = 0.5 * matrix + 0.5 * matrix.T
    if not np.all(np.isfinite(symmetric)):
        raise ValueError("Diagonal shifts require a finite assembled Hessian.")
    scale = float(np.max(np.abs(symmetric)))
    minimum_eigenvalue = 0.0
    if scale > 0.0:
        minimum_eigenvalue = float(np.min(np.linalg.eigvalsh(symmetric / scale))) * scale
    floor = max(minimum_curvature, 100.0 * float(np.spacing(scale)))
    shift = max(0.0, floor - minimum_eigenvalue)
    shifted = symmetric + shift * np.eye(symmetric.shape[0])
    if not np.isfinite(shift) or not np.all(np.isfinite(shifted)):
        raise ValueError("The required diagonal shift exceeds finite arithmetic.")
    return shifted, shift


class _MeritTrials:
    """Merit scalar of one line search that keeps the observation of its last trial.

    Each call evaluates the objective and then the residuals at the trial design and returns the l1
    merit with the weights of the iteration. Golden-section search evaluates its returned step
    last, so :meth:`observation_at` can usually give the accepted endpoint without new callback
    rows.

    Parameters
    ----------
    evaluator : ObjectiveEvaluator
        Counted evaluator of the objective f.
    constraints : ConstraintEvaluator
        Counted evaluator of the residuals c and h.
    inequality_weights, equality_weights : FloatArray
        Merit weights w and v, at least 0, one per residual.
    retain_evaluation : bool
        True also keeps the :class:`ObjectiveEvaluation` of the last trial, from the same
        objective call.
    """

    __slots__ = (
        "_constraints",
        "_equality_weights",
        "_evaluator",
        "_inequality_weights",
        "_last",
        "_retain_evaluation",
    )

    def __init__(
        self,
        evaluator: ObjectiveEvaluator,
        constraints: ConstraintEvaluator,
        inequality_weights: FloatArray,
        equality_weights: FloatArray,
        retain_evaluation: bool = False,
    ) -> None:
        """Store the evaluators and the weights; no design is evaluated."""
        self._evaluator = evaluator
        self._constraints = constraints
        self._inequality_weights = inequality_weights
        self._equality_weights = equality_weights
        self._retain_evaluation = retain_evaluation
        self._last: (
            tuple[FloatArray, float, ConstraintValues, ObjectiveEvaluation | None] | None
        ) = None

    def __call__(self, point: FloatArray) -> float:
        """Evaluate one trial design, keep its observation, and return its merit."""
        design = np.array(point, dtype=np.float64, copy=True).reshape(-1)
        value, evaluation = _objective_observation(self._evaluator, design, self._retain_evaluation)
        residuals = self._constraints(design)
        self._last = (design, value, residuals, evaluation)
        return _merit_from_values(
            value, residuals, self._inequality_weights, self._equality_weights
        )

    def observation_at(
        self, point: FloatArray
    ) -> tuple[float, ConstraintValues, ObjectiveEvaluation | None] | None:
        """Return the observation of the last trial when it equals ``point`` exactly, else None.

        Returns
        -------
        tuple[float, ConstraintValues, ObjectiveEvaluation | None] | None
            Objective value, one-row residuals, and the objective decomposition (None when not
            retained), or None when no trial was evaluated or the last trial is another design.
        """
        if self._last is not None and np.array_equal(self._last[0], point):
            return self._last[1], self._last[2], self._last[3]
        return None


def _merit_slope(
    gradient: FloatArray,
    inequality_jacobian: FloatArray,
    equality_jacobian: FloatArray,
    residuals: ConstraintValues,
    inequality_weights: FloatArray,
    equality_weights: FloatArray,
    direction: FloatArray,
) -> float:
    """Return the one-sided directional derivative D of the l1 merit along ``direction``.

    The slope at step zero is ``g @ d + sum_i w_i s_i + sum_j v_j t_j``. A violated inequality
    (``c_i > 0``) gives ``s_i = J_i @ d``, an active one (``c_i == 0``) ``max(J_i @ d, 0)``, and a
    satisfied one 0. A nonzero equality gives ``t_j = sign(h_j) * (E_j @ d)`` and a zero one
    ``abs(E_j @ d)``. The slope is exact for the linearized model and costs no evaluation. A step
    that restores feasibility while the objective rises has a negative merit slope, which
    ``g @ d`` alone would miss.

    Parameters
    ----------
    gradient : FloatArray
        Objective gradient g, shape (n_variables,).
    inequality_jacobian, equality_jacobian : FloatArray
        Jacobians J and E, one row per residual.
    residuals : ConstraintValues
        One-row residuals c and h at the current design.
    inequality_weights, equality_weights : FloatArray
        Merit weights w and v, at least 0.
    direction : FloatArray
        Search direction d, shape (n_variables,).

    Returns
    -------
    float
        Directional derivative D.
    """
    slope = float(gradient @ direction)
    inequality = residuals.inequality.reshape(-1)
    if inequality.size:
        rates = inequality_jacobian @ direction
        parts = np.where(
            inequality > 0.0, rates, np.where(inequality == 0.0, np.maximum(rates, 0.0), 0.0)
        )
        slope += float(inequality_weights @ parts)
    equality = residuals.equality.reshape(-1)
    if equality.size:
        rates = equality_jacobian @ direction
        parts = np.where(equality != 0.0, np.sign(equality) * rates, np.abs(rates))
        slope += float(equality_weights @ parts)
    return slope


def _merit_from_values(
    value: float,
    residuals: ConstraintValues,
    inequality_weights: FloatArray,
    equality_weights: FloatArray,
) -> float:
    """Return the l1 merit ``f + w @ max(c, 0) + v @ abs(h)`` from values already observed."""

    inequality = np.maximum(residuals.inequality.reshape(-1), 0.0)
    equality = np.abs(residuals.equality.reshape(-1))
    return float(
        value + np.sum(inequality_weights * inequality) + np.sum(equality_weights * equality)
    )


def _lagrangian_value(
    point: FloatArray,
    *,
    evaluator: ObjectiveEvaluator,
    constraints: ConstraintEvaluator,
    inequality_multipliers: FloatArray,
    equality_multipliers: FloatArray,
) -> float:
    """Evaluate the Lagrangian ``f + lambda @ c + mu @ h`` at one design, for a Hessian."""

    residuals = constraints(point)
    return _lagrangian_from_values(
        evaluator.scalar(point), residuals, inequality_multipliers, equality_multipliers
    )


def _lagrangian_from_values(
    value: float,
    residuals: ConstraintValues,
    inequality_multipliers: FloatArray,
    equality_multipliers: FloatArray,
) -> float:
    """Return the Lagrangian ``f + lambda @ c + mu @ h`` from values already observed."""

    return float(
        value
        + inequality_multipliers @ residuals.inequality.reshape(-1)
        + equality_multipliers @ residuals.equality.reshape(-1)
    )


def _lagrangian_values(
    points: FloatArray,
    *,
    evaluator: ObjectiveEvaluator,
    constraints: ConstraintEvaluator,
    inequality_multipliers: FloatArray,
    equality_multipliers: FloatArray,
) -> FloatArray:
    """Return the Lagrangian of each design row, for a batched Hessian sweep.

    The objective and the constraints each receive all rows in one call. The arithmetic per row is
    that of :func:`_lagrangian_value`, so a row-independent model gives the same values as one call
    per design.
    """

    residuals = constraints(points)
    values = evaluator.values(points)
    return np.array(
        [
            float(
                values[row]
                + inequality_multipliers @ residuals.inequality[row]
                + equality_multipliers @ residuals.equality[row]
            )
            for row in range(values.size)
        ]
    )


def _initial_multipliers(value: FloatArray | None, size: int, name: str) -> FloatArray:
    """Return a copy of the initial multipliers, one per residual.

    None gives zeros, and a scalar is repeated for every residual.

    Parameters
    ----------
    value : FloatArray | None
        Scalar or vector of initial multipliers, or None.
    size : int
        Number of residuals of this kind.
    name : str
        Option name for the error message.

    Returns
    -------
    FloatArray
        Multipliers, shape (size,).

    Raises
    ------
    ValueError
        A vector has another number of values.
    """

    if value is None:
        return np.zeros(size, dtype=np.float64)
    array = as_float_array(value, name="initial_lagrange_multiplier").reshape(-1)
    if array.size == 1:
        return np.full(size, array[0], dtype=np.float64)
    if array.size != size:
        raise ValueError(f"{name} must contain one value per corresponding constraint.")
    return array.copy()
