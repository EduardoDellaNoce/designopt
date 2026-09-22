"""Feasible-start active-set optimization for convex quadratic programs.

For f(x) = x.T*Q*x + c.T*x + constant, the Hessian is Q + Q.T. At each
iterate solve the equality-constrained KKT system for a direction tangent to
the working set. A negligible direction either satisfies the multiplier test
or removes a constraint with a negative inequality multiplier. Otherwise move
toward the subproblem minimizer until an inactive inequality blocks the step.
Singular systems also receive a Hessian-null-space descent check.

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
    OptimizationProblem,
)
from designopt.point.program_models import QuadraticProgram, _constraints
from designopt.point.results import (
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
)


@dataclass(frozen=True, slots=True)
class ActiveSetOptions(ImmutableArrayRecord):
    """Active-set quadratic programming controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Feasibility tolerance used to detect optimality and constraint activity.
    lagrange_tolerance : float
        Tolerance below which a Lagrange multiplier is treated as nonnegative
        when checking KKT optimality.
    save_tableau : bool
        Whether the final simplex tableau is retained in the result.
    print_tableau : bool
        Whether the tableau is printed at each iteration for diagnostics.
    """

    max_iterations: int = 100
    tolerance: float = 1e-10
    lagrange_tolerance: float = 1e-10
    save_tableau: bool = True
    print_tableau: bool = False

    def __post_init__(self) -> None:
        _validate_integer(self.max_iterations, "max_iterations", 1)
        if self.tolerance <= 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and positive.")
        if self.lagrange_tolerance < 0.0 or not np.isfinite(self.lagrange_tolerance):
            raise ValueError("lagrange_tolerance must be finite and nonnegative.")
        if not isinstance(self.save_tableau, bool) or not isinstance(self.print_tableau, bool):
            raise TypeError("save_tableau and print_tableau must be booleans.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True)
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
    initial = np.asarray(initial_design, dtype=np.float64).reshape(-1)
    if initial.size != dimension:
        raise ValueError("initial_design has incompatible dimension.")
    initial = _repair_feasible_start(program, initial, options.tolerance)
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
    active = np.abs(inequality_matrix @ initial - inequality_rhs) <= options.tolerance
    current = initial.copy()
    history: list[IterationRecord] = []
    equality_multipliers = np.zeros(equality_matrix.shape[0])
    inequality_multipliers = np.zeros(inequality_matrix.shape[0])
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    hessian = program.quadratic + program.quadratic.T
    for iteration in range(1, options.max_iterations + 1):
        active_matrix = inequality_matrix[active]
        constraints = np.vstack((equality_matrix, active_matrix))
        gradient = hessian @ current + program.linear
        if constraints.size:
            kkt = np.block(
                [
                    [hessian, constraints.T],
                    [constraints, np.zeros((constraints.shape[0], constraints.shape[0]))],
                ]
            )
            rhs = np.concatenate((-gradient, np.zeros(constraints.shape[0])))
        else:
            kkt = hessian
            rhs = -gradient
        try:
            solution = np.linalg.lstsq(kkt, rhs, rcond=None)[0]
        except np.linalg.LinAlgError as error:
            status = OptimizationStatus.NUMERICAL_ERROR
            message = str(error)
            break
        direction = solution[:dimension]
        null_descent = np.linalg.norm(kkt @ solution - rhs) > options.tolerance * (
            1.0 + np.linalg.norm(rhs)
        )
        if null_descent:
            tangent = null_space(constraints) if constraints.size else np.eye(dimension)
            null_hessian = null_space(tangent.T @ hessian @ tangent)
            null_directions = tangent @ null_hessian
            direction = -(null_directions @ (null_directions.T @ gradient))
            if np.linalg.norm(direction) <= options.tolerance:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The active-set KKT system has an unresolved residual."
                break
        multipliers = solution[dimension:]
        equality_count = equality_matrix.shape[0]
        equality_multipliers = multipliers[:equality_count]
        inequality_multipliers[:] = 0.0
        inequality_multipliers[active] = multipliers[equality_count:]
        step_size = np.inf if null_descent else 1.0
        if np.linalg.norm(direction) <= options.tolerance:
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
            blocking = denominator > options.tolerance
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
        objective = float(
            next_point @ program.quadratic @ next_point
            + program.linear @ next_point
            + program.constant
        )
        if options.save_tableau:
            history.append(
                IterationRecord(
                    iteration=iteration,
                    point=next_point.copy(),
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
    final_objective_value = float(
        current @ program.quadratic @ current + program.linear @ current + program.constant
    )

    def objective_callback(points: FloatArray) -> FloatArray:
        """Evaluate the quadratic objective for the solver.

        Parameters
        ----------
        points : FloatArray
            Sample-major design points to evaluate.

        Returns
        -------
        ndarray of shape (n_samples,)
            Quadratic objective value for every sample-major point.

        """
        return np.asarray(
            np.einsum("ij,jk,ik->i", points, program.quadratic, points)
            + points @ program.linear
            + program.constant,
            dtype=np.float64,
        )

    problem = OptimizationProblem(
        objective=objective_callback,
        initial_design=initial,
        bounds=program.bounds,
        name="quadratic_program",
    )
    return QuadraticProgrammingResult(
        problem=problem,
        point=current.copy(),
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
        inequality_multipliers=inequality_multipliers,
        equality_multipliers=equality_multipliers,
        active_inequalities=active.copy(),
    )


def _repair_feasible_start(
    program: QuadraticProgram, initial: FloatArray, tolerance: float
) -> FloatArray:
    """Project an infeasible quadratic-program start toward linear feasibility."""
    inequality_matrix, inequality_rhs, equality_matrix, equality_rhs = _constraints(program)
    clipped = np.clip(initial, program.bounds.lower, program.bounds.upper)
    inequality_ok = not inequality_matrix.size or np.all(
        inequality_matrix @ clipped <= inequality_rhs + tolerance
    )
    equality_ok = not equality_matrix.size or np.all(
        np.abs(equality_matrix @ clipped - equality_rhs) <= tolerance
    )
    if inequality_ok and equality_ok:
        return clipped
    feasibility = linprog(
        np.zeros(program.bounds.dimension),
        A_ub=inequality_matrix if inequality_matrix.size else None,
        b_ub=inequality_rhs if inequality_rhs.size else None,
        A_eq=equality_matrix if equality_matrix.size else None,
        b_eq=equality_rhs if equality_rhs.size else None,
        bounds=list(zip(program.bounds.lower, program.bounds.upper, strict=True)),
        method="highs",
    )
    if not feasibility.success or feasibility.x is None:
        raise ValueError("quadratic program is infeasible; no feasible active-set start exists.")
    return np.asarray(feasibility.x, dtype=np.float64)
