"""Shared nonlinear-constraint derivatives, feasibility, and finalization.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.optimize import linprog

from designopt.point.differentiation import (
    finite_difference_gradient,
    finite_difference_jacobian,
)
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.problem import (
    Bounds,
    ConstraintValues,
    FloatArray,
    NonlinearConstraints,
    OptimizationProblem,
    _as_real_array,
)
from designopt.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    EvaluationCounts,
    LineSearchResult,
    OptimizationStatus,
)

GradientFunction = Callable[[Callable[[FloatArray], float], FloatArray], FloatArray]


JacobianFunction = Callable[[OptimizationProblem, FloatArray], tuple[FloatArray, FloatArray]]


ConstraintConvergence = Callable[[float, float, ConstraintValues, int, float], bool]


ConstraintLineSearch = Callable[
    [Callable[[FloatArray], float], FloatArray, FloatArray, float], LineSearchResult
]


def _constraint_jacobians(
    problem: OptimizationProblem, point: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Evaluate inequality and equality Jacobians at a single design point."""
    constraints = _required_constraints(problem)
    values = constraints.evaluate(point)
    inequality_count = values.inequality.shape[1]
    equality_count = values.equality.shape[1]
    inequality = (
        finite_difference_jacobian(
            lambda candidate_point: constraints.evaluate(candidate_point).inequality.reshape(-1),
            point,
            bounds=problem.bounds,
        )
        if inequality_count
        else np.empty((0, point.size))
    )
    equality = (
        finite_difference_jacobian(
            lambda candidate_point: constraints.evaluate(candidate_point).equality.reshape(-1),
            point,
            bounds=problem.bounds,
        )
        if equality_count
        else np.empty((0, point.size))
    )
    return inequality, equality


def _objective_gradient(
    objective: Callable[[FloatArray], float],
    point: FloatArray,
    gradient_function: GradientFunction | None,
    bounds: Bounds,
) -> FloatArray:
    """Evaluate or finite-difference the scalar objective gradient."""
    value = (
        finite_difference_gradient(objective, point, bounds=bounds)
        if gradient_function is None
        else gradient_function(objective, point.copy())
    )
    gradient = _as_real_array(value, name="gradient_function").reshape(-1)
    if gradient.shape != point.shape or not np.all(np.isfinite(gradient)):
        raise ValueError("gradient_function must return one finite value per variable.")
    return gradient


def _jacobians(
    problem: OptimizationProblem,
    point: FloatArray,
    jacobian_function: JacobianFunction | None,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate supplied Jacobians or finite-difference constraint callbacks."""
    values = (
        _constraint_jacobians(problem, point)
        if jacobian_function is None
        else jacobian_function(problem, point.copy())
    )
    constraints = _required_constraints(problem).evaluate(point)
    expected_inequality = (constraints.inequality.shape[1], point.size)
    expected_equality = (constraints.equality.shape[1], point.size)
    inequality = _as_real_array(values[0], name="jacobian_function")
    equality = _as_real_array(values[1], name="jacobian_function")
    if inequality.shape != expected_inequality or equality.shape != expected_equality:
        raise ValueError("jacobian_function returned matrices with incompatible shapes.")
    if not np.all(np.isfinite(inequality)) or not np.all(np.isfinite(equality)):
        raise ValueError("jacobian_function returned non-finite values.")
    return inequality, equality


def _constrained_has_converged(
    previous_fun: float,
    next_objective_value: float,
    constraints: ConstraintValues,
    iteration: int,
    tolerance: float,
    convergence_function: ConstraintConvergence | None,
    *,
    require_feasible: bool,
    constraint_tolerance: float | None = None,
) -> bool:
    """Test step, objective, and feasibility tolerances for constrained solvers."""
    if convergence_function is not None:
        return bool(
            convergence_function(
                previous_fun, next_objective_value, constraints, iteration, tolerance
            )
        )
    feasible_tolerance = tolerance if constraint_tolerance is None else constraint_tolerance
    objective_converged = abs(next_objective_value - previous_fun) <= tolerance
    return objective_converged and (
        not require_feasible or bool(constraints.feasible(feasible_tolerance)[0])
    )


def _required_constraints(problem: OptimizationProblem) -> NonlinearConstraints:
    """Return a validated nonempty constraint sequence."""
    if problem.constraints is None:
        raise ValueError("this optimizer requires nonlinear constraints.")
    return problem.constraints


def _single_initial(problem: OptimizationProblem) -> FloatArray:
    """Return the sole initial design point required by local solvers."""
    problem.require_continuous("constrained optimization")
    if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
        np.isfinite(problem.bounds.upper)
    ):
        raise ValueError("constrained optimization requires finite bounds.")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("this optimizer requires exactly one initial point.")
    return np.asarray(problem.initial_design[0].copy(), dtype=np.float64)


def _constrained_result(
    problem: OptimizationProblem,
    current: FloatArray,
    current_objective_value: float,
    initial_objective_value: float,
    current_constraints: ConstraintValues,
    history: list[ConstrainedIteration],
    status: OptimizationStatus,
    message: str,
    evaluator: ObjectiveEvaluator,
) -> ConstrainedOptimizationResult:
    """Assemble a constrained result with consistent histories and counters."""
    feasible = bool(
        current_constraints.feasible(
            problem.constraints.tolerance if problem.constraints is not None else 0.0
        )[0]
    )
    if status is OptimizationStatus.CONVERGED and not feasible:
        status = OptimizationStatus.INFEASIBLE
        message = "The final design violates the configured constraint tolerance."
    if status is OptimizationStatus.CONVERGED and feasible:
        tolerance = problem.constraints.tolerance if problem.constraints is not None else 1e-6
        evaluator.gradient_evaluations += 1
        if not _is_stationary(problem, current, current_constraints, tolerance, evaluator.scalar):
            status = OptimizationStatus.NO_FEASIBLE_STEP
            message = "Objective stagnated before first-order stationarity was established."
    return ConstrainedOptimizationResult(
        problem=problem,
        point=current.copy(),
        objective_value=current_objective_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED and feasible,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(
            gradient=evaluator.gradient_evaluations,
            hessian=evaluator.hessian_evaluations,
            subproblems=evaluator.subproblem_evaluations,
        ),
        initial_point=_single_initial(problem),
        initial_objective_value=initial_objective_value,
        history=tuple(history),
        final_constraints=current_constraints,
    )


def _is_stationary(
    problem: OptimizationProblem,
    point: FloatArray,
    values: ConstraintValues,
    tolerance: float,
    objective: Callable[[FloatArray], float],
) -> bool:
    """Reject false convergence when the linearized feasible cone has descent."""
    gradient = finite_difference_gradient(
        objective,
        point,
        bounds=problem.bounds,
    )
    inequality, equality = _constraint_jacobians(problem, point)
    active = values.inequality.reshape(-1) >= -max(tolerance, 1e-8)
    lower = np.maximum(problem.bounds.lower - point, -1.0)
    upper = np.minimum(problem.bounds.upper - point, 1.0)
    result = linprog(
        gradient,
        A_ub=inequality[active] if np.any(active) else None,
        b_ub=np.zeros(np.count_nonzero(active)) if np.any(active) else None,
        A_eq=equality if equality.size else None,
        b_eq=np.zeros(equality.shape[0]) if equality.size else None,
        bounds=list(zip(lower, upper, strict=True)),
        method="highs",
    )
    return bool(result.success and result.fun >= -max(np.sqrt(tolerance), 1e-6))
