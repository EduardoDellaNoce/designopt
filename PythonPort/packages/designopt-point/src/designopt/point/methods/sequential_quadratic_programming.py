"""Solve constrained problems with sequential quadratic programming (SQP) and a merit search.

Accept one continuous initial point, finite bounds, configured constraints, and optional
derivative/solver callbacks. Return accepted designs, evaluator objectives, actual residuals,
counts, and iteration records. Use the Python feasible-start quadratic programming (QP) solver
unless quadratic_solver replaces it. Shift negative Hessian curvature before passing the model to
this convex solver. Search the weighted absolute-residual merit and evaluate accepted endpoints with
the original objective and constraints. Final feasibility and default stationarity verification
qualify objective-stagnation convergence. The stationarity check searches linearized feasible
directions for significant first-order objective decrease.

Minimize g.T*s + 0.5*s.T*B*s with linearized constraints and displacement bounds. Here, g is the
objective gradient and B models objective or Lagrangian curvature. The Lagrangian combines objective
and constraint terms through their multipliers. Use explicit Hessians or guarded
Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates for B. When updating Lagrangian curvature, use the
current multipliers at both secant endpoints. Secant endpoints are the designs whose displacement
and gradient change define the curvature update. QP multipliers set larger weights for the L1 merit,
which sums weighted positive inequality and absolute equality residuals. The stored objective_value
remains the evaluator scalar rather than this additional line-search merit. Local models and
derivative accuracy limit the convergence conclusions.

Examples
--------
>>> import numpy as np
>>> from designopt.point import OptimizationProblem, NonlinearConstraints
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
...     constraints=NonlinearConstraints(inequality=lambda points: points[:, :1]-0.5),
... )
>>> from designopt.point import sequential_quadratic_programming, SqpOptions
>>> result = sequential_quadratic_programming(problem, options=SqpOptions(max_iterations=20))
>>> bool(result.objective_value < 1.0)
True
>>> bool(result.final_constraints.feasible(1e-4)[0])
True
>>> first_step_residuals = result.history[0].constraints

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

import numpy as np

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designopt.core.validation import validate_integer
from designopt.point._accounting import account_evaluations
from designopt.point.differentiation import (
    DerivativePolicy,
    bfgs_hessian_update,
    finite_difference_hessian,
    is_negligible_step,
)
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.line_search import GoldenSectionOptions, golden_section_search
from designopt.point.methods._gradient import (
    GradientFunction,
    LineSearch,
    _gradient,
    _single_initial_point,
    _validated_line_search,
)
from designopt.point.methods.active_set import (
    ActiveSetOptions,
    QuadraticProgrammingResult,
    solve_quadratic_program,
)
from designopt.point.methods.constrained import (
    ConstraintConvergence,
    ConstraintEvaluator,
    JacobianFunction,
    StationarityOptions,
    _constrained_has_converged,
    _constrained_result,
    _jacobians,
    _objective_evaluator,
    _required_constraints,
)
from designopt.point.problem import Bounds, OptimizationProblem, _normalize_real_fields
from designopt.point.program_models import QuadraticProgram
from designopt.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class SqpOptions(ImmutableArrayRecord):
    """Configure sequential quadratic programming (SQP) curvature, search, and final verification.

    Default to 100 iterations and objective tolerance=1e-6. Use Lagrangian curvature by default with
    explicit numerical Hessians. If use_bfgs is true, apply guarded Broyden-Fletcher-Goldfarb-Shanno
    (BFGS) secant updates instead. curvature_tolerance defaults to 1e-12, and normalize_direction
    defaults to false. Initialize omitted constraint multipliers to zero. Use the Python active-set
    quadratic programming solver and golden-section merit search by default. StationarityOptions
    separately verifies feasible local descent before accepting stagnation convergence.

    A secant update relates design displacement to gradient change.
    Lagrangian curvature includes constraint second derivatives weighted by multipliers.
    Active-set optimization holds selected constraints at equality while solving each quadratic
    step.

    Attributes
    ----------
    derivative_policy : DerivativePolicy
        Relative steps for numerical gradients, Jacobians, and Hessians inside bounds.
        Use supplied analytic providers during final verification too.
    stationarity : StationarityOptions
        Controls for final verification, active inequalities, and feasible-descent
        linear programs. Enable verification by default.
    history_stride : int
        Retain the first and latest completed iterations, and every history_stride iterations.
        A positive integer.
    history_limit : int | None
        Positive optional limit on retained records. Keep the latest selected records.
        Retention does not change counts or completed iterations.
    max_iterations : int
        Maximum number of algorithm iterations. A nonnegative integer.
    tolerance : float
        Absolute objective-change convergence tolerance.
    use_lagrangian_quadratic_formulation : bool
        Whether the quadratic subproblem's Hessian approximates the
        Lagrangian (including constraint curvature) rather than the
        objective alone.
    curvature_tolerance : float
        Nonnegative relative BFGS curvature guard, default 1e-12.
    use_bfgs : bool
        Whether the Hessian approximation is updated via BFGS between
        iterations instead of being recomputed from scratch.
    normalize_direction : bool
        Whether the search direction is rescaled to unit norm before the line search.
    initial_inequality_multipliers : FloatArray | None
        Starting Lagrange multipliers for the inequality constraints, or
        ``None`` to initialize them at zero.
    initial_equality_multipliers : FloatArray | None
        Starting Lagrange multipliers for the equality constraints, or
        ``None`` to initialize them at zero.
    line_search_options : GoldenSectionOptions
        Controls for the golden-section line search along the descent direction.
    quadratic_program_options : ActiveSetOptions
        Controls for the active-set solver used on each quadratic subproblem.
    stop_callback : StopCallback | None
        Optional callback called after each iteration. Return true to request termination.
    """

    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)
    stationarity: StationarityOptions = field(default_factory=StationarityOptions)
    history_stride: int = 1
    history_limit: int | None = None
    max_iterations: int = 100
    tolerance: float = 1e-6
    use_lagrangian_quadratic_formulation: bool = True
    use_bfgs: bool = False
    curvature_tolerance: float = 1e-12
    normalize_direction: bool = False
    initial_inequality_multipliers: FloatArray | None = None
    initial_equality_multipliers: FloatArray | None = None
    line_search_options: GoldenSectionOptions = field(default_factory=GoldenSectionOptions)
    quadratic_program_options: ActiveSetOptions = field(default_factory=ActiveSetOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate curvature controls, multiplier seeds, and the supplied solver policies.

        Require finite multiplier scalars or vectors and the documented policy types.
        Multipliers weight constraint curvature.
        The curvature guard controls acceptance of secant updates.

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
            validate_integer(self.history_limit, "history_limit", minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if not np.isfinite(self.curvature_tolerance) or self.curvature_tolerance < 0.0:
            raise ValueError("curvature_tolerance must be finite and nonnegative")
        if self.tolerance < 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and nonnegative.")
        for name in (
            "use_lagrangian_quadratic_formulation",
            "use_bfgs",
            "normalize_direction",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        for name in ("initial_inequality_multipliers", "initial_equality_multipliers"):
            value = getattr(self, name)
            if value is not None:
                array = as_float_array(value, name=name)
                if array.ndim > 1 or not np.all(np.isfinite(array)):
                    raise ValueError(f"{name} must be a finite scalar or vector.")
        if not isinstance(self.line_search_options, GoldenSectionOptions):
            raise TypeError("line_search_options must be GoldenSectionOptions.")
        if not isinstance(self.quadratic_program_options, ActiveSetOptions):
            raise TypeError("quadratic_program_options must be ActiveSetOptions.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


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
    convergence_function: ConstraintConvergence | None = None,
) -> ConstrainedOptimizationResult:
    """Solve a constrained objective with sequential quadratic programming (SQP) and merit search.

    Use one continuous initial point, finite bounds, and analytic or bounded numerical derivatives.
    Solve a convexified quadratic step model with linearized constraints. Update merit weights from
    its multipliers and search within the bounded step segment. Return actual objective/residual
    endpoints, counts, termination evidence, and retained history. The quadratic and merit models
    guide local movement; final feasibility and stationarity checks qualify convergence.
    Stationarity checks for significant first-order objective decrease along linearized feasible
    directions.

    Convexification shifts negative Hessian curvature so the step model has nonnegative curvature in
    every direction. Lagrange multipliers weight constraint effects. The merit function combines the
    objective and constraint violation to compare trial steps.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem containing the objective, constraints, bounds, and initial design.
    options : SqpOptions | None
        Hessian model, initial multipliers, line search, subproblem budget,
        convergence, and outer iterations. If omitted, use :class:`SqpOptions` defaults.
    gradient_function : GradientFunction | None
        Optional ``(scalar, copied_point) -> gradient`` callback for the
        supplied scalar objective. Return one finite real component per variable;
        the result is flattened to shape ``(n_variables,)``.
        If omitted, use bound-aware finite differences under derivative_policy.
    hessian_function : Callable[[Callable[[FloatArray], float], FloatArray], FloatArray] | None
        Optional ``(scalar, copied_point) -> Hessian`` callback, used when
        use_bfgs is false. The supplied scalar is the objective or Lagrangian,
        according to use_lagrangian_quadratic_formulation. Return a finite real
        matrix with shape ``(n_variables, n_variables)``. The method symmetrizes it
        and shifts negative curvature for the quadratic subproblem.
    jacobian_function : JacobianFunction | None
        Optional ``(problem, copied_point) -> (inequality, equality)`` callback.
        Return finite real Jacobian matrices with one residual per row and
        one variable per column. An absent family has shape ``(0, n_variables)``.
        If omitted, use bound-aware finite differences under derivative_policy.
    quadratic_solver : QuadraticSubproblemSolver | None
        Optional ``(quadratic_program, initial_step) -> QuadraticProgrammingResult``
        callback. The program uses displacement coordinates; initial_step is zero.
        Return the displacement in point and the constraint multiplier estimates.
        If omitted, use the package active-set quadratic-program solver.
    line_search_function : LineSearch | None
        Optional ``(merit_scalar, point, direction, maximum_step)`` callback.
        Return LineSearchResult. Treat design vectors as read-only.
        Return a finite step_size within ``[0, maximum_step]``.
        The selected multiplier is used even if the search reports nonconvergence.
    convergence_function : ConstraintConvergence | None
        Optional ``(previous, next, constraints, iteration, tolerance) -> bool``
        callback. previous and next are consecutive scalar objective values;
        constraints contains the next design's actual residuals in one row.
        Iteration starts at one. A true decision triggers final verification.

    Returns
    -------
    ConstrainedOptimizationResult
        Final design, objective, constraint residuals, status, and evaluation counts.
        Include retained design, objective, and constraint records for outer iterations.
    """

    options = SqpOptions() if options is None else options
    constraints = _required_constraints(problem)
    evaluator = _objective_evaluator(problem)
    current = _single_initial_point(problem)
    initial_objective_value = evaluator.scalar(current)
    current_objective_value = initial_objective_value
    current_constraints = constraints(current)
    dimension = problem.bounds.dimension
    hessian = np.eye(dimension)
    # Objective gradient and constraint Jacobians at the previous design. The BFGS update
    # combines them with the current multipliers instead of differentiating there again.
    previous_derivatives: tuple[FloatArray, FloatArray, FloatArray] | None = None
    previous_point: FloatArray | None = None
    history: list[ConstrainedIteration] = []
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
    for iteration in range(1, options.max_iterations + 1):
        evaluator.gradient_evaluations += 1
        gradient = _gradient(
            evaluator.scalar,
            current,
            options.derivative_policy.gradient_relative_step,
            gradient_function,
            problem.bounds,
            value_at_point=current_objective_value,
        )
        inequality_jacobian, equality_jacobian = _jacobians(
            problem, current, jacobian_function, options.derivative_policy
        )
        update_gradient = gradient.copy()
        if options.use_lagrangian_quadratic_formulation:
            update_gradient += inequality_jacobian.T @ inequality_multipliers
            update_gradient += equality_jacobian.T @ equality_multipliers
        if options.use_bfgs:
            if previous_derivatives is not None and previous_point is not None:
                # The secant pair compares one function at two designs. With the Lagrangian
                # formulation that function uses the current multipliers at both designs, so
                # combine the stored previous derivatives with the current multipliers.
                previous_objective_gradient, previous_inequality, previous_equality = (
                    previous_derivatives
                )
                previous_gradient = previous_objective_gradient.copy()
                if options.use_lagrangian_quadratic_formulation:
                    previous_gradient += previous_inequality.T @ inequality_multipliers
                    previous_gradient += previous_equality.T @ equality_multipliers
                hessian, _ = bfgs_hessian_update(
                    hessian,
                    current - previous_point,
                    update_gradient - previous_gradient,
                    curvature_tolerance=options.curvature_tolerance,
                )
        else:
            # Zero multipliers make the Lagrangian equal to the objective.
            # The objective scalar then gives the same Hessian without constraint rows.
            hessian_objective = evaluator.scalar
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
            evaluator.hessian_evaluations += 1
            hessian = as_float_array(
                finite_difference_hessian(
                    hessian_objective,
                    current,
                    relative_step=options.derivative_policy.hessian_relative_step,
                    bounds=problem.bounds,
                )
                if hessian_function is None
                else hessian_function(hessian_objective, current.copy()),
                name="hessian_function",
            )
            if hessian.shape != (dimension, dimension) or not np.all(np.isfinite(hessian)):
                raise ValueError("hessian_function must return a finite square variable matrix.")
        # The quadratic program subsolver requires a positive semidefinite Hessian.
        # Shift negative curvature. Retain the objective gradient and actual merit values.
        # Verify stationarity before accepting final convergence.
        hessian = 0.5 * (hessian + hessian.T)
        minimum_eigenvalue = float(np.min(np.linalg.eigvalsh(hessian)))
        if minimum_eigenvalue < 0.0:
            scale = max(float(np.linalg.norm(hessian, ord=2)), 1.0)
            hessian += np.eye(dimension) * (-minimum_eigenvalue + 1e-8 * scale)
        qp = QuadraticProgram(
            quadratic=0.5 * hessian,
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
        if not qp_result.success:
            status = (
                OptimizationStatus.NO_FEASIBLE_STEP
                if qp_result.status is OptimizationStatus.INFEASIBLE
                else qp_result.status
            )
            message = "SQP subproblem failed: " + qp_result.message
            break
        step = qp_result.point
        negligible, norm, _ = is_negligible_step(step, np.concatenate((current, current + step)))
        if negligible:
            candidate = current.copy()
        else:
            direction = step / norm if options.normalize_direction else step
            maximum = norm if options.normalize_direction else 1.0
            inequality_multiplier = qp_result.inequality_multipliers[
                : current_constraints.inequality.shape[1]
            ]
            equality_multiplier = qp_result.equality_multipliers
            inequality_multipliers = inequality_multiplier.copy()
            equality_multipliers = equality_multiplier.copy()
            if iteration == 1:
                inequality_weights = 1.1 * np.abs(inequality_multiplier) + options.tolerance
                equality_weights = 1.1 * np.abs(equality_multiplier) + options.tolerance
            else:
                inequality_weights = np.maximum(
                    1.1 * np.abs(inequality_multiplier) + options.tolerance,
                    0.5
                    * (
                        inequality_weights + 1.1 * np.abs(inequality_multiplier) + options.tolerance
                    ),
                )
                equality_weights = np.maximum(
                    1.1 * np.abs(equality_multiplier) + options.tolerance,
                    0.5
                    * (equality_weights + 1.1 * np.abs(equality_multiplier) + options.tolerance),
                )

            merit = partial(
                _merit_value,
                evaluator=evaluator,
                constraints=constraints,
                inequality_weights=inequality_weights.copy(),
                equality_weights=equality_weights.copy(),
            )
            search = (
                golden_section_search(
                    merit,
                    current,
                    direction,
                    maximum,
                    options=options.line_search_options,
                )
                if line_search_function is None
                else line_search_function(merit, current, direction, maximum)
            )
            search = _validated_line_search(search, maximum)
            candidate = problem.bounds.clip(current + search.step_size * direction)[0]
        next_objective_value = evaluator.scalar(candidate)
        next_constraints = constraints(candidate)
        history.append(
            ConstrainedIteration(
                iteration=iteration,
                point=candidate.copy(),
                objective_value=next_objective_value,
                constraints=next_constraints,
            )
        )
        converged = _constrained_has_converged(
            current_objective_value,
            next_objective_value,
            next_constraints,
            iteration,
            options.tolerance,
            convergence_function,
            require_feasible=True,
        )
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
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break
        if converged:
            status = OptimizationStatus.CONVERGED
            message = "SQP objective and feasibility tolerances are satisfied."
            break
    return _constrained_result(
        problem,
        current,
        current_objective_value,
        initial_objective_value,
        current_constraints,
        history,
        status,
        message,
        evaluator,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
        derivative_policy=options.derivative_policy,
        stationarity=options.stationarity,
    )


def _merit_value(
    point: FloatArray,
    *,
    evaluator: ObjectiveEvaluator,
    constraints: ConstraintEvaluator,
    inequality_weights: FloatArray,
    equality_weights: FloatArray,
) -> float:
    """Return the evaluator scalar plus weighted absolute constraint penalties at one point.

    Use positive inequality residuals and absolute equality residuals with the captured iteration
    weights. This L1 merit sums constraint magnitudes to guide line search while the result stores
    the ordinary evaluator scalar.

    L1 denotes a sum of absolute magnitudes.
    Here, satisfied inequalities contribute zero and equality residuals contribute their absolute
    values. The value is ``f + w @ max(c, 0) + v @ abs(h)``.

    Parameters
    ----------
    point : FloatArray
        Design vector, shape (n_variables,).
    evaluator : ObjectiveEvaluator
        Evaluator of the scalar objective f.
    constraints : ConstraintEvaluator
        Evaluator of the inequality residuals c and equality residuals h.
    inequality_weights, equality_weights : FloatArray
        Nonnegative merit weights w and v, one per residual.

    Returns
    -------
    float
        L1 merit value; it is at least f when the weights are nonnegative.
    """

    value = evaluator.scalar(point)
    residuals = constraints(point)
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

    Add each inequality and equality residual multiplied by its supplied multiplier
    to the evaluator scalar.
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
    return float(
        evaluator.scalar(point)
        + inequality_multipliers @ residuals.inequality.reshape(-1)
        + equality_multipliers @ residuals.equality.reshape(-1)
    )


def _initial_multipliers(value: FloatArray | None, size: int, name: str) -> FloatArray:
    """Return one initial multiplier per corresponding constraint.

    If value is None, return zeros of length size.
    Expand a scalar to every row; otherwise, require exactly size flattened values.
    Return a copy so later solver updates do not modify the caller's array.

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
