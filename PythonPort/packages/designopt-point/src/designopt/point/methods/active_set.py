"""Feasible-start active-set optimization for convex quadratic programs.

For f(x) = x.T*Q*x + c.T*x + constant, the Hessian is Q + Q.T. At each
iterate solve positive curvature in the working-set tangent space and recover
its KKT multipliers. A negligible direction either satisfies the multiplier test
or removes a constraint with a negative inequality multiplier. Otherwise move
toward the subproblem minimizer until an inactive inequality blocks the step.
Design coordinates and constraint rows are scaled before solving the KKT
system. Every positive tangent eigenvalue is retained; only true flat components
receive a Hessian-null-space descent check. An
independent convex supporting-plane lower bound verifies a claimed optimum.

Infeasible starts are repaired with a HiGHS feasibility LP. Native iteration
history stores accepted iterates when save_tableau is enabled (the legacy
option name does not imply a simplex tableau). The final result provides
multipliers and the active-inequality mask. Variable bounds are represented as
additional inequalities after the caller's inequality rows.

Examples
--------
>>> import numpy as np
>>> from designopt.point import Bounds, QuadraticProgram, solve_quadratic_program
>>> program = QuadraticProgram(quadratic=np.array([[1.0]]), linear=np.array([-2.0]),
...                            constant=0.0, bounds=Bounds([0.0], [2.0]))
>>> result = solve_quadratic_program(program, [0.0])
>>> np.allclose(result.point, [1.0], atol=1e-10)
True
>>> accepted_step = result.history[0]

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point.options import _validate_integer
from designopt.point.problem import (
    BoolArray,
    FloatArray,
    _as_real_array,
    _normalize_real_fields,
)
from designopt.point.program_models import (
    QuadraticProgram,
    _constraints,
    _symmetric_part,
    typed_program_to_problem,
)
from designopt.point.results import (
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
)


@dataclass(frozen=True, slots=True, eq=False)
class ActiveSetOptions(ImmutableArrayRecord):
    """Active-set quadratic programming controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Relative scaled-coordinate feasibility and primal/dual gap tolerance.
    lagrange_tolerance : float
        Tolerance below which a Lagrange multiplier is treated as nonnegative
        when checking KKT optimality in normalized objective/constraint units.
        Returned multipliers are converted to the caller's coefficient units.
    save_tableau : bool
        Whether accepted active-set iterates are retained in the result.
    print_tableau : bool
        Whether active-set diagnostics are printed at each iteration.
    """

    max_iterations: int = 100
    tolerance: float = 1e-10
    lagrange_tolerance: float = 1e-10
    save_tableau: bool = True
    print_tableau: bool = False

    def __post_init__(self) -> None:
        _normalize_real_fields(self)
        _validate_integer(self.max_iterations, "max_iterations", 1)
        if self.tolerance <= 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and positive.")
        if self.lagrange_tolerance < 0.0 or not np.isfinite(self.lagrange_tolerance):
            raise ValueError("lagrange_tolerance must be finite and nonnegative.")
        if not isinstance(self.save_tableau, bool) or not isinstance(self.print_tableau, bool):
            raise TypeError("save_tableau and print_tableau must be booleans.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class QuadraticProgrammingResult(OptimizationResult):
    """Active-set QP result with final multipliers.

    Attributes
    ----------
    inequality_multipliers : FloatArray
        Stored inequality multipliers.
    equality_multipliers : FloatArray
        Stored equality multipliers.
    active_inequalities : BoolArray
        Stored active inequalities.
    """

    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    active_inequalities: BoolArray


class _FeasibilityError(Exception):
    """Carry mathematical or numerical QP repair failure independently of input errors."""

    def __init__(self, status: OptimizationStatus, message: str) -> None:
        self.status = status
        super().__init__(message)


def solve_quadratic_program(
    program: QuadraticProgram,
    initial_design: object,
    *,
    options: ActiveSetOptions | None = None,
) -> QuadraticProgrammingResult:
    """Solve a convex QP with a feasible-start active-set method.

    Parameters
    ----------
    program : QuadraticProgram
        Convex quadratic coefficients, affine constraints, and variable bounds.
    initial_design : object
        Initial design point or sample-major starting population.
    options : ActiveSetOptions | None
        Active-set iteration budget, feasibility/Lagrange tolerances, and
        tableau retention/printing controls; :class:`ActiveSetOptions` defaults
        are used when omitted.

    Returns
    -------
    QuadraticProgrammingResult
        Optimal design/objective, final multipliers and active inequalities,
        termination data, and accepted-iterate history when retained.

    """

    options = ActiveSetOptions() if options is None else options
    dimension = program.bounds.dimension
    program_inequality, program_inequality_rhs, equality_matrix, _ = _constraints(program)
    initial = _as_real_array(initial_design, name="initial_design").reshape(-1)
    if initial.size != dimension or not np.all(np.isfinite(initial)):
        raise ValueError("initial_design has incompatible dimension.")
    try:
        initial = _repair_feasible_start(program, initial, options.tolerance)
    except _FeasibilityError as error:
        candidate = np.clip(initial, program.bounds.lower, program.bounds.upper)
        objective = float(
            candidate @ program.quadratic @ candidate
            + program.linear @ candidate
            + program.constant
        )
        return QuadraticProgrammingResult(
            problem=typed_program_to_problem(
                program,
                name="quadratic_program",
                initial_design=candidate,
                tolerance=options.tolerance,
            ),
            point=candidate,
            objective_value=objective,
            initial_point=candidate,
            initial_objective_value=objective,
            status=error.status,
            success=False,
            message=str(error),
            n_iterations=0,
            counts=EvaluationCounts(),
            history=(),
            inequality_multipliers=np.zeros(program_inequality.shape[0] + 2 * dimension),
            equality_multipliers=np.zeros(equality_matrix.shape[0]),
            active_inequalities=np.zeros(program_inequality.shape[0] + 2 * dimension, dtype=bool),
        )
    inequality_matrix = np.vstack(
        (
            program_inequality,
            np.eye(dimension),
            -np.eye(dimension),
        )
    )
    inequality_rhs = np.concatenate(
        (program_inequality_rhs, program.bounds.upper, -program.bounds.lower)
    )
    origin = initial.copy()
    widths = program.bounds.width
    coordinate_scale = np.where(np.isfinite(widths) & (widths > 0.0), widths, 1.0)
    inequality_matrix = inequality_matrix * coordinate_scale
    inequality_rhs = inequality_rhs - (inequality_matrix / coordinate_scale) @ origin
    equality_matrix = equality_matrix * coordinate_scale
    _, _, _, equality_rhs = _constraints(program)
    equality_rhs = equality_rhs - (equality_matrix / coordinate_scale) @ origin
    inequality_scale = np.max(np.abs(inequality_matrix), axis=1)
    inequality_scale[inequality_scale == 0.0] = 1.0
    equality_scale = (
        np.max(np.abs(equality_matrix), axis=1) if equality_matrix.shape[0] else np.empty(0)
    )
    equality_scale[equality_scale == 0.0] = 1.0
    inequality_matrix = inequality_matrix / inequality_scale[:, None]
    inequality_rhs = inequality_rhs / inequality_scale
    equality_matrix = equality_matrix / equality_scale[:, None]
    equality_rhs = equality_rhs / equality_scale
    hessian = program.quadratic + program.quadratic.T
    scaled_hessian = coordinate_scale[:, None] * hessian * coordinate_scale[None, :]
    scaled_linear = coordinate_scale * (hessian @ origin + program.linear)
    objective_scale = (
        max(float(np.max(np.abs(scaled_hessian))), float(np.max(np.abs(scaled_linear)))) or 1.0
    )
    hessian = scaled_hessian / objective_scale
    linear = scaled_linear / objective_scale
    lower = (program.bounds.lower - origin) / coordinate_scale
    upper = (program.bounds.upper - origin) / coordinate_scale
    active = np.abs(inequality_rhs) <= options.tolerance
    current = np.zeros(dimension)
    history: list[IterationRecord] = []
    equality_multipliers = np.zeros(equality_matrix.shape[0])
    inequality_multipliers = np.zeros(inequality_matrix.shape[0])
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    for iteration in range(1, options.max_iterations + 1):
        active_matrix = inequality_matrix[active]
        constraints = np.vstack((equality_matrix, active_matrix))
        gradient = hessian @ current + linear
        try:
            direction, multipliers, null_descent = _quadratic_tangent_step(
                hessian, gradient, constraints
            )
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            status = OptimizationStatus.NUMERICAL_ERROR
            message = str(error)
            break
        equality_count = equality_matrix.shape[0]
        equality_multipliers = multipliers[:equality_count]
        inequality_multipliers[:] = 0.0
        inequality_multipliers[active] = multipliers[equality_count:]
        step_size = np.inf if null_descent else 1.0
        if np.linalg.norm(direction) <= options.tolerance * np.linalg.norm(current):
            active_negative = active & (inequality_multipliers < -options.lagrange_tolerance)
            if np.any(active_negative):
                remove = int(np.argmin(inequality_multipliers))
                active[remove] = False
                step_size = 0.0
                next_point = current.copy()
            else:
                status = OptimizationStatus.OPTIMAL
                message = "Karush--Kuhn--Tucker conditions are satisfied."
                next_point = current.copy()
        else:
            inactive = ~active
            denominator = inequality_matrix[inactive] @ direction
            residual = inequality_rhs[inactive] - inequality_matrix[inactive] @ current
            ratios = np.full(denominator.shape, np.inf)
            blocking = denominator > 0.0
            ratios[blocking] = residual[blocking] / denominator[blocking]
            if ratios.size and np.min(ratios) < step_size:
                local_index = int(np.argmin(ratios))
                step_size = max(0.0, float(ratios[local_index]))
                inactive_indices = np.flatnonzero(inactive)
                active[int(inactive_indices[local_index])] = True
            if not np.isfinite(step_size):
                status = OptimizationStatus.UNBOUNDED
                message = "A feasible Hessian-null-space descent ray is unbounded."
                break
            next_point = current + step_size * direction
        next_design = origin + coordinate_scale * next_point
        objective = float(
            next_design @ program.quadratic @ next_design
            + program.linear @ next_design
            + program.constant
        )
        if options.save_tableau:
            history.append(
                IterationRecord(
                    iteration=iteration,
                    point=next_design.copy(),
                    objective_value=objective,
                )
            )
        if options.print_tableau:
            active_indices = np.flatnonzero(active).tolist()
            print(
                f"active-set iteration {iteration}: objective={objective:.12g}, "
                f"active={active_indices}"
            )
        current = next_point
        if status is OptimizationStatus.OPTIMAL:
            break
    if status is OptimizationStatus.OPTIMAL:
        failure = _quadratic_optimality_message(
            hessian,
            linear,
            current,
            lower,
            upper,
            inequality_matrix,
            inequality_rhs,
            equality_matrix,
            equality_rhs,
            inequality_multipliers,
            equality_multipliers,
            options.tolerance,
        )
        if failure is not None:
            status, message = OptimizationStatus.NUMERICAL_ERROR, failure
    current_design = origin + coordinate_scale * current
    final_objective_value = float(
        current_design @ program.quadratic @ current_design
        + program.linear @ current_design
        + program.constant
    )

    problem = typed_program_to_problem(
        program, name="quadratic_program", initial_design=initial, tolerance=options.tolerance
    )
    return QuadraticProgrammingResult(
        problem=problem,
        point=current_design.copy(),
        objective_value=final_objective_value,
        status=status,
        success=status is OptimizationStatus.OPTIMAL,
        message=message,
        n_iterations=iteration,
        counts=EvaluationCounts(),
        initial_point=initial.copy(),
        initial_objective_value=float(
            initial @ program.quadratic @ initial + program.linear @ initial + program.constant
        ),
        history=tuple(history),
        inequality_multipliers=inequality_multipliers * objective_scale / inequality_scale,
        equality_multipliers=equality_multipliers * objective_scale / equality_scale,
        active_inequalities=active.copy(),
    )


def _quadratic_tangent_step(
    hessian: FloatArray, gradient: FloatArray, constraints: FloatArray
) -> tuple[FloatArray, FloatArray, bool]:
    """Solve positive tangent curvature without a relative Hessian rank cutoff."""
    dimension = gradient.size
    tangent = null_space(constraints) if constraints.size else np.eye(dimension)
    reduced_hessian = tangent.T @ hessian @ tangent
    reduced_hessian = _symmetric_part(reduced_hessian)
    eigenvalues, eigenvectors = np.linalg.eigh(reduced_hessian)
    tangent_gradient = tangent.T @ gradient
    components = eigenvectors.T @ tangent_gradient
    positive = eigenvalues > 0.0
    flat = ~positive
    # Only dot-product roundoff in the flat projection is discounted. A tiny
    # uncancelled slope remains significant regardless of other eigenvalues.
    uncertainty = (
        32.0
        * np.finfo(np.float64).eps
        * max(1, dimension)
        * (np.abs(eigenvectors[:, flat]).T @ np.abs(tangent_gradient))
    )
    null_components = components[flat].copy()
    null_components[np.abs(null_components) <= uncertainty] = 0.0
    null_descent = bool(np.any(null_components != 0.0))
    if null_descent:
        direction = -(tangent @ (eigenvectors[:, flat] @ null_components))
        direction /= np.linalg.norm(direction)
    else:
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            direction = -(
                tangent
                @ (eigenvectors[:, positive] @ (components[positive] / eigenvalues[positive]))
            )
    if not np.all(np.isfinite(direction)):
        raise FloatingPointError("The quadratic tangent direction exceeds finite precision.")
    multipliers = (
        np.linalg.lstsq(constraints.T, -(gradient + hessian @ direction), rcond=None)[0]
        if constraints.size
        else np.empty(0)
    )
    return direction, multipliers, null_descent


def _quadratic_optimality_message(
    hessian: FloatArray,
    linear: FloatArray,
    current: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    inequalities: FloatArray,
    inequality_rhs: FloatArray,
    equalities: FloatArray,
    equality_rhs: FloatArray,
    inequality_multipliers: FloatArray,
    equality_multipliers: FloatArray,
    tolerance: float,
) -> str | None:
    """Check scaled feasibility and a curvature-aware convex dual lower bound."""
    inequality_residual = inequalities @ current - inequality_rhs
    equality_residual = equalities @ current - equality_rhs
    if np.any(inequality_residual > tolerance * (1.0 + np.abs(inequality_rhs))):
        return "The quadratic candidate violates an inequality constraint."
    if np.any(np.abs(equality_residual) > tolerance * (1.0 + np.abs(equality_rhs))):
        return "The quadratic candidate violates an equality constraint."
    positive_multipliers = np.maximum(inequality_multipliers, 0.0)
    gradient = hessian @ current + linear
    residual = (
        gradient + inequalities.T @ positive_multipliers + equalities.T @ equality_multipliers
    )
    linear_bound = _quadratic_box_support(residual, current, lower, upper)
    eigenvalues, eigenvectors = np.linalg.eigh(hessian)
    positive_curvature = eigenvalues > 0.0
    components = eigenvectors.T @ residual
    with np.errstate(over="ignore", divide="ignore", under="ignore"):
        range_bound = -0.5 * np.sum(
            (components[positive_curvature] / np.sqrt(eigenvalues[positive_curvature])) ** 2
        )
    null_residual = eigenvectors[:, ~positive_curvature] @ components[~positive_curvature]
    quadratic_bound = float(range_bound) + _quadratic_box_support(
        null_residual, current, lower, upper
    )
    minimum_linear_change = max(linear_bound, quadratic_bound)
    finite_inequalities = np.isfinite(inequality_rhs)
    gap = float(
        positive_multipliers[finite_inequalities] @ inequality_residual[finite_inequalities]
        + equality_multipliers @ equality_residual
        - minimum_linear_change
    )
    value = float(0.5 * current @ hessian @ current + linear @ current)
    if not np.isfinite(gap) or abs(gap) > tolerance * max(1.0, abs(value)):
        return "The quadratic primal/dual objective gap exceeds tolerance."
    return None


def _quadratic_box_support(
    residual: FloatArray, current: FloatArray, lower: FloatArray, upper: FloatArray
) -> float:
    """Minimize a linear residual over finite or unbounded coordinate movements."""
    positive = residual > 0.0
    negative = residual < 0.0
    if np.any(positive & ~np.isfinite(lower)) or np.any(negative & ~np.isfinite(upper)):
        return -np.inf
    return float(
        residual[positive] @ (lower[positive] - current[positive])
        + residual[negative] @ (upper[negative] - current[negative])
    )


def _repair_feasible_start(
    program: QuadraticProgram, initial: FloatArray, tolerance: float
) -> FloatArray:
    """Project an infeasible quadratic-program start toward linear feasibility."""
    inequality_matrix, inequality_rhs, equality_matrix, equality_rhs = _constraints(program)
    clipped = np.clip(initial, program.bounds.lower, program.bounds.upper)
    widths = program.bounds.width
    coordinate_scale = np.where(np.isfinite(widths) & (widths > 0.0), widths, 1.0)
    zero_inequalities = np.all(inequality_matrix == 0.0, axis=1)
    zero_equalities = np.all(equality_matrix == 0.0, axis=1)
    if np.any(inequality_rhs[zero_inequalities] < 0.0) or np.any(
        equality_rhs[zero_equalities] != 0.0
    ):
        raise _FeasibilityError(
            OptimizationStatus.INFEASIBLE, "quadratic program has a violated constant constraint."
        )
    scaled_inequality = inequality_matrix * coordinate_scale
    scaled_equality = equality_matrix * coordinate_scale
    inequality_scale = (
        np.max(np.abs(scaled_inequality), axis=1) if scaled_inequality.shape[0] else np.empty(0)
    )
    equality_scale = (
        np.max(np.abs(scaled_equality), axis=1) if scaled_equality.shape[0] else np.empty(0)
    )
    inequality_scale[inequality_scale == 0.0] = 1.0
    equality_scale[equality_scale == 0.0] = 1.0
    normalized_inequality = scaled_inequality / inequality_scale[:, None]
    normalized_equality = scaled_equality / equality_scale[:, None]
    normalized_inequality_rhs = (inequality_rhs - inequality_matrix @ clipped) / inequality_scale
    normalized_equality_rhs = (equality_rhs - equality_matrix @ clipped) / equality_scale
    if np.all(normalized_inequality_rhs >= -tolerance) and np.all(
        np.abs(normalized_equality_rhs) <= tolerance
    ):
        return clipped
    feasibility = linprog(
        np.zeros(program.bounds.dimension),
        A_ub=normalized_inequality if normalized_inequality.size else None,
        b_ub=normalized_inequality_rhs if normalized_inequality_rhs.size else None,
        A_eq=normalized_equality if normalized_equality.size else None,
        b_eq=normalized_equality_rhs if normalized_equality_rhs.size else None,
        bounds=list(
            zip(
                (program.bounds.lower - clipped) / coordinate_scale,
                (program.bounds.upper - clipped) / coordinate_scale,
                strict=True,
            )
        ),
        method="highs",
    )
    if not feasibility.success or feasibility.x is None:
        status = (
            OptimizationStatus.INFEASIBLE
            if feasibility.status == 2
            else OptimizationStatus.NUMERICAL_ERROR
        )
        raise _FeasibilityError(status, "quadratic program feasibility repair failed.")
    return np.asarray(clipped + coordinate_scale * feasibility.x, dtype=np.float64)
