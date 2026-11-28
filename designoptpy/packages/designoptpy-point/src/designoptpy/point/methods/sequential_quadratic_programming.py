# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Solve constrained problems with sequential quadratic programming (SQP) and a merit search.

The method accepts one continuous initial point, finite or outward infinite bounds, configured
constraints, and optional derivative and solver callbacks. It returns accepted designs, evaluator
objectives, actual residuals, counts, and iteration records. The method uses the Python
feasible-start quadratic programming (QP) solver unless quadratic_solver replaces it. It searches
the weighted absolute-residual merit and evaluates accepted endpoints with the original objective
and constraints. Final feasibility and default stationarity verification qualify
objective-stagnation convergence. The stationarity check searches linearized feasible directions
for significant first-order objective decrease.

The step model minimizes g.T*s + 0.5*s.T*B*s with linearized constraints and displacement bounds.
Here, g is the objective gradient and B models objective or Lagrangian curvature. The Lagrangian
combines objective and constraint terms through their multipliers. The method uses explicit
Hessians or Powell-damped Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates for B
(:func:`damped_bfgs_hessian_update`). When it updates Lagrangian curvature, it uses the newest
multipliers at both secant endpoints. Secant endpoints are the designs whose displacement and
gradient change define the curvature update.

Curvature policy. The QP subsolver needs positive semidefinite curvature. With the default
``curvature_policy="diagonal-shift"``, the method symmetrizes B and raises its smallest
eigenvalue to ``max(minimum_subproblem_curvature, 100 * spacing(max|B|))`` with a multiple of the
identity matrix. A positive definite step model has a unique step and unique multipliers. The
shift adds ``shift * norm(step)**2 / 2`` to the model: it penalizes long steps and changes the
direction and the multipliers on nonconvex problems. Zero or weak curvature is also lifted to the
floor, so a zero Hessian gives a strongly regularized, bound-limited step instead of a
linear-program vertex step.
``curvature_policy="strict"`` passes B unchanged, so indefinite curvature raises ValueError in
:class:`QuadraticProgram`. The result reports every shift and the summary counts.

Merit function. The line search minimizes the l1 merit ``f + w @ max(c, 0) + v @ abs(h)`` with
weights from the QP multipliers lambda. The first weights are
``w = abs(lambda) + max(1, abs(lambda))``. Later weights are
``w = max(w_new, 0.5 * (w_old + w_new))``. An exact penalty needs weights strictly above the
multipliers. The margin ``max(1, abs(lambda))`` also penalizes a violated constraint whose current
multiplier is zero, so a constraint-restoring direction decreases the merit. The stored
objective_value remains the evaluator scalar rather than the merit. Local models and derivative
accuracy limit the convergence conclusions. The algorithm follows Nocedal and Wright, Numerical
Optimization, and Boggs and Tolle (1995).

The merit search receives the design bounds and the known merit of the current design. The known
merit saves one objective row and one row per constraint callback in each search. The bounds keep
every trial inside the callback domain: rounding of ``x + t * d`` cannot leave the box. The
golden-section search evaluates its returned step last, so the accepted endpoint reuses the
objective value and residuals of that trial. The numerical Hessian stencil also starts from the
known objective, or the known Lagrangian, of the current design. Each reuse saves one objective row
and one row per constraint callback. The reuse assumes a deterministic model;
``SqpOptions.reuse_observations=False`` evaluates both designs again for a model that can change
between calls. A QP step
that passes a bound by the QP tolerance is first clipped to that bound. Otherwise its rounding-level
outward component would limit the line to step zero and reject a useful step.

A rejected merit search keeps the current design and stops with NO_FEASIBLE_STEP. A move that does
not decrease the merit is no longer a descent step of the method. Only a rejected zero step whose
stopping rule passes can converge.

A QP step below the subproblem accuracy is a zero step. For such a step, every coordinate lies
within its rounding scale (:func:`is_negligible_step`) or within ``10 * tolerance * width``. The
tolerance is ``quadratic_program_options.tolerance``, and the width is the finite bound width of
the coordinate. The stopping rule then decides at the unchanged design, and a zero step that does
not converge stops the run. This removes roundoff from the stop decision: two algebraically equal
constraint formulations give the same status. The tradeoff is that a true step below the
subproblem accuracy is not taken.

A failed step subproblem stops the run at the last accepted design. An INFEASIBLE QP gives
NO_FEASIBLE_STEP: the linearization has no feasible step, which does not prove nonlinear
infeasibility. Every other QP status gives NUMERICAL_ERROR. The QP status is not passed through,
because a QP iteration limit or an unbounded QP model is not an SQP budget stop or an unbounded
objective. ``SqpResult.subproblem_failure`` keeps the failed QP result.

Infinite bounds. An outward infinite bound gives a free step coordinate in the QP. The QP and the
zero-step test scale such a coordinate by one instead of its width.

When the evaluation budget denies a callback batch, the run stops with MAX_EVALUATIONS at the last
accepted design. A denied initial objective batch returns the initial design with a NaN objective
and no residuals. A denied initial constraint batch keeps the observed start objective with no
residuals and ``feasible=None`` (the budget-stop contract in
:mod:`designoptpy.point.methods.constrained`).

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

Here, feasible means that the configured optimization constraints are satisfied.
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
    LineSearch,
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
    """Configure sequential quadratic programming (SQP) curvature, search, and final verification.

    The defaults are 100 iterations and objective tolerance=1e-6. The method uses Lagrangian
    curvature with explicit numerical Hessians by default. If use_bfgs is true, it applies
    Powell-damped Broyden-Fletcher-Goldfarb-Shanno (BFGS) secant updates instead.
    ``curvature_policy="diagonal-shift"`` shifts weak or indefinite curvature to the floor
    ``minimum_subproblem_curvature=1e-8``; normalize_direction defaults to false. Omitted
    constraint multipliers start at zero. The defaults use the Python active-set quadratic
    programming solver and golden-section merit search. StationarityOptions separately verifies
    feasible local descent before accepting stagnation convergence.

    A secant update relates design displacement to gradient change.
    Lagrangian curvature includes constraint second derivatives weighted by multipliers.
    Active-set optimization holds selected constraints at equality while solving each quadratic
    step.

    Attributes
    ----------
    derivative_policy : DerivativePolicy
        Finite-difference steps, step mode, stencils, and row cap of the numerical gradients,
        Jacobians, and Hessians inside bounds; see :class:`~designoptpy.point.DerivativePolicy`.
        The final verification keeps the nominal three-point stencil. Supplied analytic
        providers also serve final verification.
    stationarity : StationarityOptions
        Controls for final verification, active inequalities, and feasible-descent
        linear programs. Verification is enabled by default.
    retain_derivative_records : bool
        False (default) keeps no finite-difference record. True stores in each iteration record
        the :class:`~designoptpy.core.numdiff.DerivativeResult` of the objective gradient
        (``gradient_record``), of the stacked constraint Jacobian
        (``constraint_jacobian_record``), and of the numerical Hessian (``hessian_record``)
        that the iteration computed by finite differences. A record holds the evaluated probe
        designs, their values, the stencil offsets, the requested steps, and the row count. It
        is None for an analytic callback and, for the Hessian, with ``use_bfgs=True``. The
        switch is independent of history thinning and of the final stationarity check, which
        keeps no record. Tradeoff: a gradient or Jacobian record holds about ``2 n`` rows and a
        Hessian record about ``2 n**2`` rows of ``n`` coordinates per iteration; iterates,
        counts, and statuses do not change.
    history_stride : int
        The history retains the first and latest completed iterations, and every history_stride
        iterations. A positive integer.
    history_limit : int | None
        None or a nonnegative cap on retained records; ``0`` keeps no record. The history keeps
        the latest selected records. Retention does not change counts or completed iterations,
        and ``stop_callback`` still sees every completed record.
    retain_evaluations : bool
        True (default) stores in each record's ``evaluation`` the :class:`ObjectiveEvaluation`
        of its point. It comes from the objective call that produced ``objective_value``: the
        start, the accepted line-search endpoint, or the stored observation of the last merit
        trial (``reuse_observations``). A zero step or a rejected search keeps the evaluation of
        the unchanged design. It costs no extra row. False stores None.
    retain_derivatives : bool
        True (default) stores in each record's ``linearization`` the objective gradient and the
        constraint Jacobians of the iteration, taken at the design before the iteration, and in
        ``curvature_matrix`` the curvature matrix of the step model before the diagonal shift.
        One record then keeps about ``n + n * (m + p) + n * n`` more numbers for n variables,
        m inequality residuals, and p equality residuals. False stores None in both fields.
        The finite-difference records follow the separate switch ``retain_derivative_records``.
    max_iterations : int
        Maximum number of algorithm iterations. A nonnegative integer.
    tolerance : float
        Absolute objective-change convergence tolerance.
    objective_relative_tolerance : float
        Finite nonnegative relative partner of ``tolerance``, default 0. The default rule stops
        when the objective change is at most
        ``tolerance + objective_relative_tolerance * max(|f_previous|, |f_current|)``
        (:func:`~designoptpy.point.objective_change_within_tolerance`). Zero keeps the
        absolute rule bit for bit. A custom ``convergence_function`` receives only ``tolerance``.
    use_lagrangian_quadratic_formulation : bool
        Whether the quadratic subproblem's Hessian approximates the
        Lagrangian (including constraint curvature) rather than the
        objective alone.
    use_bfgs : bool
        Whether the Hessian approximation is updated via BFGS between
        iterations instead of being recomputed from scratch. The update starts from the identity
        matrix and applies :func:`damped_bfgs_hessian_update` once per iteration.
    curvature_policy : {'diagonal-shift', 'strict'}
        Treatment of weak or indefinite subproblem curvature, default ``'diagonal-shift'``.
        ``'diagonal-shift'`` adds the reported multiple of the identity matrix that raises the
        smallest eigenvalue of the symmetrized matrix to the curvature floor. ``'strict'`` passes
        the matrix unchanged, so indefinite curvature raises ValueError in
        :class:`QuadraticProgram`. The ``'strict'`` policy makes indefinite curvature an error
        instead of a silent model change.
    minimum_subproblem_curvature : float
        Positive finite curvature floor of the diagonal shift, in Hessian units, default 1e-8.
        The floor is ``max(minimum_subproblem_curvature, 100 * spacing(max|B|))``, so it also
        allows for rounding at the matrix scale.
    normalize_direction : bool
        Whether the search direction is rescaled to unit norm before the line search.
    initial_inequality_multipliers : FloatArray | None
        Starting Lagrange multipliers for the inequality constraints, or
        ``None`` to initialize them at zero.
    initial_equality_multipliers : FloatArray | None
        Starting Lagrange multipliers for the equality constraints, or
        ``None`` to initialize them at zero.
    reuse_final_derivatives : bool
        True (default) lets the final stationarity check reuse the objective gradient and the
        constraint Jacobians of the last iteration when the run ends at exactly that design,
        for example after a zero step. The check then makes no derivative rows; the verdict is
        the same for a deterministic model, because the function, the design, the steps, and
        the base values are the same. Under an evaluation budget, a check that a new estimate
        would exceed can then complete. The reuse assumes a deterministic model: set False for
        a model that can change between calls, so the check always estimates new derivatives.
        The reuse applies only with the three-point ``first_derivative_stencil`` and without
        ``gradient_relative_points`` and ``jacobian_relative_points`` (both None), the nominal
        stencils of the check.
    line_search_options : GoldenSectionOptions | BacktrackingOptions
        Merit line search along the step direction; its type selects the search. The default
        :class:`GoldenSectionOptions` brackets and sections the line, about nine or more merit
        samples per iteration. :class:`BacktrackingOptions` selects Armijo backtracking from the
        unit step: it accepts the first trial t with ``merit(x + t d) <= merit(x) + c t D``,
        often after one to three samples. D is the one-sided directional derivative of the L1
        merit at x, formed from the gradient, the Jacobians, and the residuals that the
        iteration already holds, so it costs no model row. Tradeoff: Armijo accepts the first
        sufficient decrease and does not minimize along the line, so steps, iteration counts,
        and statuses can differ from the golden-section default.
    quadratic_program_options : ActiveSetOptions
        Controls for the active-set solver used on each quadratic subproblem, including its
        start-repair budget ``feasibility_max_iterations``. A failed subproblem stops the run.
        INFEASIBLE becomes NO_FEASIBLE_STEP. Every other status becomes NUMERICAL_ERROR, for
        example MAX_ITERATIONS from an exhausted start repair. The run message holds the
        subproblem status and message, and ``SqpResult.subproblem_failure`` holds the QP result.
        Its ``tolerance`` (default 1e-10) also sets the zero-step accuracy
        ``10 * tolerance * width``.
    reuse_observations : bool
        Whether the method answers two requests from observations that it already holds at
        exactly the same design, default True. First, the accepted line-search endpoint reuses
        the objective value and residuals of the last merit trial when that trial is the
        endpoint; golden-section search evaluates its returned step last. Second, the numerical
        Hessian stencil uses the known objective, or the Lagrangian formed from the known
        objective and residuals, as its center value. Each reuse saves one objective row and one
        row per nonlinear constraint callback. The reuse assumes a deterministic model: the
        same design gives the same values. Set False for a model that can change between calls;
        the method then evaluates both designs again. The gradient and Jacobian stencils always
        use the held values at the current design as their base value.
    stop_callback : StopCallback | None
        Optional callback called after each iteration. A true return value requests termination.
    """

    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)
    stationarity: StationarityOptions = field(default_factory=StationarityOptions)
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
        """Validate curvature controls, multiplier seeds, and the supplied solver policies.

        The method requires finite multiplier scalars or vectors and the documented policy types.
        Multipliers weight constraint curvature.
        The curvature policy and floor control the convexified step model.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`SqpOptions`.

        Returns
        -------
        None
            The method validates and initializes this SqpOptions instance in place. It returns no
            value.

        Raises
        ------
        TypeError
            If counts, policy objects, Boolean switches, or stop_callback have invalid types.
        ValueError
            If counts, tolerances, or multiplier values violate their declared limits.
        """
        _normalize_real_fields(self)
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy")
        if not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions")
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
    """Record one sequential quadratic programming (SQP) iteration.

    ``point``, ``objective_value``, and ``constraints`` describe the design after the iteration:
    the accepted line-search endpoint, or the unchanged design after a zero step or a rejected
    search. The record also keeps the curvature shift, the BFGS update, the Lagrange multipliers,
    the merit weights, the step size, the search direction, and the line search.

    Attributes
    ----------
    starting_point : FloatArray
        Design before the iteration, shape (n_variables,).
    search_direction : FloatArray
        QP step direction, shape (n_variables,); zero for a zero step.
    step_size : float
        Applied multiple of ``search_direction``; zero after a zero step or a rejected search.
    line_search : LineSearchResult | None
        Merit search along the direction; None for a zero step.
    curvature_shift : float
        Diagonal shift added to the curvature matrix; zero with ``curvature_policy='strict'``.
    bfgs_update : BfgsUpdateRecord | None
        Damped BFGS update of this iteration; None without BFGS and at the first iteration.
    inequality_multipliers, equality_multipliers : FloatArray
        QP multipliers of the explicit inequality and equality residuals.
    inequality_weights, equality_weights : FloatArray
        Merit weights of the line search, strictly above the absolute multipliers.
    gradient_record : DerivativeResult | None
        Finite-difference record of the objective gradient at the start of the iteration, kept
        with ``retain_derivative_records=True``; None (default) otherwise and for
        ``gradient_function``. Its ``values[0, 0]`` is the gradient.
    constraint_jacobian_record : DerivativeResult | None
        Finite-difference record of the stacked constraint Jacobian at the start of the
        iteration, kept with ``retain_derivative_records=True``; None (default) otherwise, for
        ``jacobian_function``, and without constraint residuals. Its ``values[0]`` holds the
        inequality rows followed by the equality rows, and ``function_values`` holds the
        inequality residuals followed by the equality residuals of each evaluated design.
    hessian_record : DerivativeResult | None
        Finite-difference record of the numerical objective or Lagrangian Hessian of this
        iteration, kept with ``retain_derivative_records=True``; None (default) otherwise, with
        ``use_bfgs=True``, and for ``hessian_function``. Its ``values[0, 0]`` is the Hessian.
    linearization : ConstraintLinearization | None
        Objective gradient and constraint Jacobians of this iteration, taken at
        ``starting_point``. None when ``SqpOptions.retain_derivatives`` is False.
    curvature_matrix : FloatArray | None
        Curvature matrix of the step model before the diagonal shift, shape
        (n_variables, n_variables): the finite-difference or supplied Hessian of the objective or
        the Lagrangian, or the damped BFGS matrix. None when ``SqpOptions.retain_derivatives``
        is False.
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
    """Constrained result with the curvature-shift summary and subproblem-failure evidence of SQP.

    Attributes
    ----------
    curvature_modification_count : int
        Number of iterations whose curvature matrix received a positive diagonal shift.
    maximum_curvature_shift : float
        Largest diagonal shift of the run, zero when no shift occurred.
    subproblem_failure : QuadraticProgrammingResult | None
        Result of the step subproblem that failed and stopped the run, with its status, message,
        and active-set evidence; None when no subproblem failed. The run status is then
        NO_FEASIBLE_STEP (an INFEASIBLE QP) or NUMERICAL_ERROR (every other QP status).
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
    line_search_function: LineSearch | None = None,
    convergence_function: ConvergenceFunction | None = None,
) -> SqpResult:
    """Solve a constrained objective with sequential quadratic programming (SQP) and merit search.

    The method needs one continuous initial point, finite or outward infinite bounds, and analytic
    or bounded numerical derivatives. It solves a convexified quadratic step model with linearized
    constraints. It updates merit weights from the multipliers of that model and searches within
    the bounded step segment. It returns actual objective and residual endpoints, counts,
    termination evidence, the curvature-shift summary, and retained :class:`SqpIteration`
    records. The quadratic and merit models guide local movement; final feasibility and
    stationarity checks qualify convergence. The stationarity check looks for significant
    first-order objective decrease along linearized feasible directions.

    Convexification (``curvature_policy="diagonal-shift"``) raises the smallest eigenvalue of the
    curvature matrix to a positive floor, so the step model is positive definite. Lagrange
    multipliers weight constraint effects. The merit function combines the objective and
    constraint violation to compare trial steps; its weights stay strictly above the absolute
    multipliers. A rejected merit search keeps the current design and stops with
    NO_FEASIBLE_STEP, unless the search rejected a zero step and the stopping rule passes at the
    unchanged feasible design.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem containing the objective, constraints, bounds, and initial design.
    options : SqpOptions | None
        Hessian model, initial multipliers, line search, subproblem budget,
        convergence, and outer iterations. If omitted, the method uses :class:`SqpOptions`
        defaults.
    gradient_function : GradientFunction | None
        Optional ``(scalar, copied_point) -> gradient`` callback for the
        supplied scalar objective. The callback returns one finite real component per variable;
        the method flattens the result to shape ``(n_variables,)``.
        If omitted, the method uses bound-aware finite differences under derivative_policy.
    hessian_function : Callable[[Callable[[FloatArray], float], FloatArray], FloatArray] | None
        Optional ``(scalar, copied_point) -> Hessian`` callback, used when
        use_bfgs is false. The supplied scalar is the objective or Lagrangian,
        according to use_lagrangian_quadratic_formulation. The callback returns a finite real
        symmetric matrix with shape ``(n_variables, n_variables)``. The method accepts an
        asymmetry ``max|H - H.T|`` up to ``1e-8 * max|H|``, the rounding of mixed second
        derivatives. It uses the symmetric part ``0.5 * H + 0.5 * H.T`` and applies the
        curvature policy for the quadratic subproblem. A larger asymmetry raises ValueError, as
        in :func:`modified_newton`.
    jacobian_function : JacobianFunction | None
        Optional ``(problem, copied_point) -> (inequality, equality)`` callback.
        The callback returns finite real Jacobian matrices with one residual per row and
        one variable per column. An absent family has shape ``(0, n_variables)``.
        If omitted, the method uses bound-aware finite differences under derivative_policy.
    quadratic_solver : QuadraticSubproblemSolver | None
        Optional ``(quadratic_program, initial_step) -> QuadraticProgrammingResult``
        callback. The program uses displacement coordinates; initial_step is zero.
        The result holds the displacement in point and the constraint multiplier estimates.
        If omitted, the method uses the package active-set quadratic-program solver.
    line_search_function : LineSearch | None
        Optional ``(merit_scalar, point, direction, maximum_step, *, starting_value,
        directional_derivative)`` callback. The method passes the merit at the current design
        and the one-sided directional derivative of the merit along the direction (see
        ``SqpOptions.line_search_options``), so the callback needs no evaluation for them.
        The callback returns a LineSearchResult and must treat design vectors as read-only.
        The returned step_size is finite and lies within ``[0, maximum_step]``.
        ``converged=True`` accepts the
        step. ``converged=False`` rejects it: the method keeps the current design whatever
        ``step_size`` holds and stops with NO_FEASIBLE_STEP, unless the last rejected trial has
        step zero and the stopping rule passes at the unchanged feasible design.
    convergence_function : ConvergenceFunction | None
        Optional ``(state) -> bool`` stop rule that replaces the objective-change rule.
        ``state`` is a :class:`~designoptpy.point.ConvergenceState` with the iteration (from
        one), the accepted design ``point`` and the design ``starting_point`` before the
        iteration (equal after a zero step), their evaluator scalars, ``tolerance`` of the
        options, and the one-row residuals at ``point`` in ``constraints``. A true decision at a
        feasible design triggers final verification.

    Returns
    -------
    SqpResult
        Final design, objective, constraint residuals, status, evaluation counts, the
        curvature-shift summary, the failed subproblem result (``subproblem_failure``), and
        retained :class:`SqpIteration` records. The status is CONVERGED when the stopping rule
        and feasibility hold and the final stationarity check passes. It is STALLED when that
        check fails. NO_FEASIBLE_STEP means a rejected merit search, an infeasible QP
        subproblem, or a zero step whose stopping rule fails. INFEASIBLE means a zero step whose
        stopping rule passed at an infeasible design. NUMERICAL_ERROR means that a QP subproblem
        failed with another status, for example its iteration limit. The other statuses are
        STOPPED and MAX_ITERATIONS. MAX_EVALUATIONS means that the evaluation budget denied a
        batch, also one of the stationarity check. A budget stop keeps the last accepted
        design. A denied initial objective batch
        gives the initial design, a NaN objective, and ``final_constraints=None``; a denied
        initial constraint batch keeps the observed start objective with
        ``final_constraints=None`` and ``feasible=None``.

    Raises
    ------
    ValueError
        A Hessian or Jacobian callback returns an invalid matrix (a Hessian also when it is not
        symmetric within rounding), the diagonal shift needs a nonfinite matrix or value, or
        ``curvature_policy='strict'`` meets indefinite curvature.
    FloatingPointError
        A damped BFGS update produces a nonfinite matrix.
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
    """Raise the smallest eigenvalue of a symmetrized curvature matrix to a positive floor.

    The function symmetrizes B as ``0.5 * B + 0.5 * B.T``. It computes the smallest eigenvalue on
    the matrix scaled by ``max|B|``, which keeps the eigenvalue computation in a well-scaled
    range. It adds ``shift = max(0, floor - lambda_min)`` times the identity matrix, with
    ``floor = max(minimum_curvature, 100 * spacing(max|B|))``. The second term allows for
    floating-point rounding of the eigenvalue at the matrix scale. Zero, weak, and negative
    curvature all receive the shift, so the step model is positive definite and has a unique
    step and unique multipliers.

    Parameters
    ----------
    matrix : FloatArray
        Square curvature matrix B, shape (n_variables, n_variables).
    minimum_curvature : float
        Positive finite floor in Hessian units.

    Returns
    -------
    tuple[FloatArray, float]
        The shifted symmetric matrix and the nonnegative shift.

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
    """Evaluate merit line-search trials and keep the observation of the last trial.

    The merit search calls an instance as its scalar. Each call evaluates the objective and then
    the residuals at the trial design, and returns the L1 merit ``f + w @ max(c, 0) + v @ abs(h)``
    with the weights of the iteration. L1 denotes a sum of absolute magnitudes: satisfied
    inequalities contribute zero and equality residuals contribute their absolute values. The
    result stores the ordinary objective value, not the merit.

    The instance keeps the last trial design with its objective value and residuals, and with
    its objective decomposition when ``retain_evaluation`` is True. Golden-section search
    evaluates its returned step last, so the accepted SQP endpoint is usually that trial.
    :meth:`observation_at` then returns the kept values, and the endpoint needs no new callback
    rows. The reuse of an exactly equal design keeps deterministic results unchanged.

    Parameters
    ----------
    evaluator : ObjectiveEvaluator
        Evaluator of the scalar objective f.
    constraints : ConstraintEvaluator
        Evaluator of the inequality residuals c and equality residuals h.
    inequality_weights, equality_weights : FloatArray
        Nonnegative merit weights w and v, one per residual.
    retain_evaluation : bool
        Whether the last trial also keeps its :class:`ObjectiveEvaluation`.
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
        """Initialize the merit scalar of one search without evaluating a design.

        Parameters
        ----------
        evaluator : ObjectiveEvaluator
            Evaluator of the scalar objective f; it counts the callback rows.
        constraints : ConstraintEvaluator
            Evaluator of the residuals c and h; it counts the callback rows.
        inequality_weights, equality_weights : FloatArray
            Nonnegative merit weights w and v, one per residual.
        retain_evaluation : bool
            Whether each trial keeps its objective decomposition, default False. It makes the
            same objective call either way.

        Returns
        -------
        None
            The constructor stores the evaluators and weights and an empty last trial.
        """
        self._evaluator = evaluator
        self._constraints = constraints
        self._inequality_weights = inequality_weights
        self._equality_weights = equality_weights
        self._retain_evaluation = retain_evaluation
        self._last: (
            tuple[FloatArray, float, ConstraintValues, ObjectiveEvaluation | None] | None
        ) = None

    def __call__(self, point: FloatArray) -> float:
        """Evaluate one trial design, keep its observation, and return its L1 merit.

        Parameters
        ----------
        point : FloatArray
            Trial design vector, shape (n_variables,).

        Returns
        -------
        float
            L1 merit value; it is at least f when the weights are nonnegative.
        """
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
        """Return the observation of the last trial when it equals ``point``.

        Parameters
        ----------
        point : FloatArray
            Accepted design vector, shape (n_variables,).

        Returns
        -------
        tuple[float, ConstraintValues, ObjectiveEvaluation | None] | None
            The kept objective value, the one-row residuals, and the objective decomposition
            (None when not retained), or None when no trial was evaluated or the last trial is
            another design.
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
    """Return the one-sided directional derivative of the L1 merit along ``direction``.

    The merit is ``f + w @ max(c, 0) + v @ abs(h)``. Its slope at step zero is
    ``g @ d + sum_i w_i s_i + sum_j v_j t_j``. A violated inequality (``c_i > 0``) gives
    ``s_i = J_i @ d``, an active one (``c_i == 0``) gives ``max(J_i @ d, 0)``, and a satisfied
    one (``c_i < 0``) gives zero. A nonzero equality gives ``t_j = sign(h_j) * (E_j @ d)`` and a
    zero equality ``abs(E_j @ d)``. The positive part and the absolute value have one-sided
    derivatives at zero, so this slope is exact for the linearized model. A step that restores
    feasibility while the objective rises has a negative merit slope, which the objective slope
    ``g @ d`` alone would miss.

    Parameters
    ----------
    gradient : FloatArray
        Objective gradient g at the current design, shape (n_variables,).
    inequality_jacobian, equality_jacobian : FloatArray
        Jacobians J and E at the current design, one row per residual.
    residuals : ConstraintValues
        One-row residuals c and h at the current design.
    inequality_weights, equality_weights : FloatArray
        Nonnegative merit weights w and v of the search.
    direction : FloatArray
        Search direction d, shape (n_variables,).

    Returns
    -------
    float
        Directional derivative D of the merit; it needs no model evaluation.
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
    """Return the L1 merit ``f + w @ max(c, 0) + v @ abs(h)`` from values already observed.

    This form needs no callback, so a line search can start from the known merit of a design.

    Parameters
    ----------
    value : float
        Evaluator scalar f of the design.
    residuals : ConstraintValues
        One-row inequality residuals c and equality residuals h of the design.
    inequality_weights, equality_weights : FloatArray
        Nonnegative merit weights w and v, one per residual.

    Returns
    -------
    float
        L1 merit value; it is at least f when the weights are nonnegative.
    """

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
    """Return the current sequential quadratic programming (SQP) Lagrangian scalar.

    The function adds each inequality and equality residual multiplied by its supplied
    multiplier to the evaluator scalar.
    This scalar gives numerical or analytic Hessian providers the selected
    constraint-curvature model. The value is ``f + lambda @ c + mu @ h``.

    Parameters
    ----------
    point : FloatArray
        Design vector, shape (n_variables,).
    evaluator : ObjectiveEvaluator
        Evaluator of the scalar objective f.
    constraints : ConstraintEvaluator
        Evaluator of the inequality residuals c and equality residuals h.
    inequality_multipliers, equality_multipliers : FloatArray
        Multipliers lambda and mu, one per residual.

    Returns
    -------
    float
        Lagrangian value at ``point``.
    """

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
    """Return the Lagrangian ``f + lambda @ c + mu @ h`` from values already observed.

    This form needs no callback, so the Hessian stencil can start from the known value of the
    current design. :func:`_lagrangian_value` uses the same expression after its evaluation.

    Parameters
    ----------
    value : float
        Evaluator scalar f of the design.
    residuals : ConstraintValues
        One-row inequality residuals c and equality residuals h of the design.
    inequality_multipliers, equality_multipliers : FloatArray
        Multipliers lambda and mu, one per residual.

    Returns
    -------
    float
        Lagrangian value of the design.
    """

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
    """Return the SQP Lagrangian of each design row, for a batched Hessian sweep.

    Each row gets ``f + lambda @ c + mu @ h`` with the arithmetic of :func:`_lagrangian_value`,
    so a row-independent model gives the same value as one call per design. The constraint
    sources and the objective each receive all rows in one call.

    Parameters
    ----------
    points : FloatArray
        Design rows, shape (n_rows, n_variables).
    evaluator : ObjectiveEvaluator
        Evaluator of the scalar objective f.
    constraints : ConstraintEvaluator
        Evaluator of the inequality residuals c and equality residuals h.
    inequality_multipliers, equality_multipliers : FloatArray
        Multipliers lambda and mu, one per residual.

    Returns
    -------
    FloatArray
        Lagrangian value of each row, shape (n_rows,).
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
    """Return one initial multiplier per corresponding constraint.

    If value is None, the function returns zeros of length size.
    It expands a scalar to every row; otherwise it requires exactly size flattened values.
    It returns a copy, so later solver updates do not modify the caller's array.

    Parameters
    ----------
    value : FloatArray | None
        Scalar or vector of initial multipliers, or None.
    size : int
        Number of constraints of this kind.
    name : str
        Option name used in the error message.

    Returns
    -------
    FloatArray
        Multiplier copy, shape (size,). Values are not range-checked here.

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
