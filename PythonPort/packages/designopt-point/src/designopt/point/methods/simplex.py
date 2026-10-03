"""Native dense two-phase simplex with retained pivot history.

Shift variables by their finite lower bounds and scale design coordinates by
finite movement ranges to obtain dimensionless nonnegative variables,
add slack/surplus and artificial variables as needed, and perform phase I to
find a feasible basis. Remove artificial variables, then perform phase II on
the original linear objective. Each pivot updates the tableau by Gauss--Jordan
elimination. This is a native implementation; solve_linear_program is a separate
HiGHS adapter and does not expose its internal pivots.

SimplexIteration records the post-pivot tableau, basis, entering variable,
leaving row, and phase. Its tableau objective belongs to the transformed phase
problem; the final result maps the design and objective back to the caller's
coordinates. Lower bounds must be finite; empty lower bounds mean zero. Empty
upper bounds mean no upper limit. Every completed pivot is retained.

Examples
--------
>>> import numpy as np
>>> from designopt.point import simplex
>>> result = simplex([-1.0], 0.0, None, None, None, None, [0.0], [2.0])
>>> np.allclose(result.point, [2.0], atol=1e-10)
True
>>> bool(np.isclose(result.objective_value, -2.0, atol=1e-10))
True
>>> final_pivot = result.history[-1]

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point.options import _validate_integer
from designopt.point.problem import (
    Bounds,
    FloatArray,
    IntArray,
    _as_real_array,
    _as_real_scalar,
    _normalize_real_fields,
)
from designopt.point.program_models import LinearProgram, _matrix, _rhs, typed_program_to_problem
from designopt.point.results import (
    EvaluationCounts,
    IterationRecord,
    LinearProgrammingResult,
    OptimizationStatus,
)


@dataclass(frozen=True, slots=True, eq=False)
class SimplexOptions(ImmutableArrayRecord):
    """Dense two-phase simplex controls.

    Attributes
    ----------
    max_iterations : int
        Maximum total pivots across both phases and artificial-basis cleanup.
    tolerance : float
        Relative primal/dual certificate tolerance after coordinate and row scaling.
        Positive nonbasic reduced costs are never discarded by this tolerance.
    """

    max_iterations: int = 100
    tolerance: float = 1e-10

    def __post_init__(self) -> None:
        _normalize_real_fields(self)
        _validate_integer(self.max_iterations, "max_iterations", 0)
        if self.tolerance <= 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and positive.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SimplexIteration(IterationRecord):
    """One post-pivot simplex tableau.

    Attributes
    ----------
    tableau : FloatArray
        Tableau after the Gauss--Jordan pivot, including the objective row and right-hand side.
    phase : int
        One for feasibility restoration or two for the original objective.
    entering_variable : int
        Zero-based entering column index in the transformed tableau.
    leaving_row : int
        Zero-based constraint row selected by the ratio test.
    basis : IntArray
        Basic-variable column indices after the pivot.
    tableau_objective : float
        Objective value of the transformed phase problem at the recorded basis.
    """

    tableau: FloatArray
    phase: int
    entering_variable: int
    leaving_row: int
    basis: IntArray
    tableau_objective: float


@dataclass(frozen=True, slots=True)
class _TableauPivot:
    """Internal post-pivot snapshot."""

    tableau: FloatArray
    design: FloatArray
    tableau_objective: float
    entering_variable: int
    leaving_row: int
    basis: IntArray


@dataclass(frozen=True, slots=True)
class _TableauSolve:
    """Internal result from solving one simplex phase."""

    tableau: FloatArray
    pivots: tuple[_TableauPivot, ...]
    status: OptimizationStatus
    message: str
    basis: IntArray


def simplex(
    linear: object,
    constant: float,
    inequality_matrix: object | None,
    inequality_rhs: object | None,
    equality_matrix: object | None,
    equality_rhs: object | None,
    lower: object,
    upper: object,
    *,
    options: SimplexOptions | None = None,
) -> LinearProgrammingResult:
    """Solve an LP with an inspectable dense two-phase simplex tableau.

    Empty lower bounds use the classical nonnegative-variable convention.
    Empty upper bounds leave every variable unbounded above. Every completed
    Gauss--Jordan pivot is retained as a :class:`SimplexIteration`.

    Parameters
    ----------
    linear : object
        One objective coefficient per design variable.
    constant : float
        Additive objective offset, excluded from pivot decisions but included
        in ``objective_value``.
    inequality_matrix : object | None
        Inequality coefficient matrix with one constraint per row.
    inequality_rhs : object | None
        Right-hand side corresponding to inequality rows.
    equality_matrix : object | None
        Equality coefficient matrix with one constraint per row.
    equality_rhs : object | None
        Right-hand side corresponding to equality rows.
    lower : object
        Per-variable lower bounds.
    upper : object
        Per-variable upper bounds.
    options : SimplexOptions | None
        One shared pivot budget across phase I, artificial-basis cleanup and
        phase II, plus relative scaled-tableau optimality/feasibility tolerance.

    Returns
    -------
    LinearProgrammingResult
        Optimal design/objective, slack values, phase summaries, termination
        data, and the complete native pivot history.

    """

    simplex_options = SimplexOptions() if options is None else options
    coefficients = _as_real_array(linear, name="linear").reshape(-1)
    if coefficients.size == 0 or not np.all(np.isfinite(coefficients)):
        raise ValueError("linear must contain at least one finite coefficient.")
    constant = _as_real_scalar(constant, name="constant")
    if not np.isfinite(constant):
        raise ValueError("constant must be finite.")
    dimension = coefficients.size
    inequalities = _matrix(inequality_matrix, dimension, "inequality_matrix")
    inequality_values = _rhs(inequality_rhs, inequalities.shape[0], "inequality_rhs")
    equalities = _matrix(equality_matrix, dimension, "equality_matrix")
    equality_values = _rhs(equality_rhs, equalities.shape[0], "equality_rhs")
    lower_values = _simplex_lower_bound(lower, dimension)
    upper_values = _simplex_upper_bound(upper, dimension)
    bounds = Bounds(lower_values, upper_values)
    return _dense_two_phase_simplex(
        coefficients,
        float(constant),
        inequalities,
        inequality_values,
        equalities,
        equality_values,
        bounds,
        simplex_options,
    )


def _simplex_lower_bound(value: object, dimension: int) -> FloatArray:
    """Normalize an optional simplex lower bound; empty means zero."""

    if value is None or np.asarray(value).size == 0:
        return np.zeros(dimension, dtype=np.float64)
    lower = _as_real_array(value, name="bound").reshape(-1)
    if lower.size != dimension or not np.all(np.isfinite(lower)):
        raise ValueError("simplex lower bounds must be finite and match the objective dimension.")
    return lower


def _simplex_upper_bound(value: object, dimension: int) -> FloatArray:
    """Normalize an optional simplex upper bound; empty means +infinity."""

    if value is None or np.asarray(value).size == 0:
        return np.full(dimension, np.inf, dtype=np.float64)
    upper = _as_real_array(value, name="bound").reshape(-1)
    if upper.size != dimension or np.any(np.isnan(upper)) or np.any(np.isneginf(upper)):
        raise ValueError("simplex upper bounds must match the objective dimension and not be NaN.")
    return upper


def _dense_two_phase_simplex(
    linear: FloatArray,
    constant: float,
    inequality_matrix: FloatArray,
    inequality_rhs: FloatArray,
    equality_matrix: FloatArray,
    equality_rhs: FloatArray,
    bounds: Bounds,
    options: SimplexOptions,
) -> LinearProgrammingResult:
    """Solve independently scaled rows with an explicit constraint-owned basis."""

    dimension = linear.size
    finite_upper = np.isfinite(bounds.upper)
    inequalities = np.vstack((inequality_matrix, np.eye(dimension)[finite_upper]))
    rhs = np.concatenate((inequality_rhs, bounds.upper[finite_upper]))
    shifted_rhs = rhs - inequalities @ bounds.lower
    shifted_equalities = equality_rhs - equality_matrix @ bounds.lower
    inequality_count = inequalities.shape[0]
    equality_count = equality_matrix.shape[0]
    coordinate_limits = _simplex_coordinate_limits(
        inequalities, shifted_rhs, equality_matrix, shifted_equalities, bounds.width
    )
    coordinate_scale = _simplex_coordinate_scale(
        inequalities, shifted_rhs, equality_matrix, shifted_equalities, coordinate_limits
    )
    transformed_inequalities = inequalities * coordinate_scale
    transformed_equalities = equality_matrix * coordinate_scale
    if not np.all(np.isfinite(transformed_inequalities)) or not np.all(
        np.isfinite(transformed_equalities)
    ):
        raise ValueError("simplex coordinate scaling exceeds finite precision.")
    # Scale by coefficient magnitude, excluding the RHS. Thus 1e-12*x <= 1
    # and x <= 1e12 have identical transformed rows and pivot decisions.
    inequality_scale = (
        np.max(np.abs(transformed_inequalities), axis=1) if inequality_count else np.empty(0)
    )
    equality_scale = (
        np.max(np.abs(transformed_equalities), axis=1) if equality_count else np.empty(0)
    )
    inequality_scale[inequality_scale == 0.0] = 1.0
    equality_scale[equality_scale == 0.0] = 1.0
    rows = transformed_inequalities / inequality_scale[:, None]
    shifted_rhs = shifted_rhs / inequality_scale
    equalities = transformed_equalities / equality_scale[:, None]
    shifted_equalities = shifted_equalities / equality_scale
    violated = shifted_rhs < 0.0
    rows[violated] *= -1.0
    shifted_rhs[violated] *= -1.0
    negative = shifted_equalities < 0.0
    equalities[negative] *= -1.0
    shifted_equalities[negative] *= -1.0
    artificial_count = int(np.count_nonzero(violated)) + equality_count
    first_artificial = dimension + inequality_count
    variable_count = first_artificial + artificial_count
    constraint_count = inequality_count + equality_count
    coefficients = np.zeros((constraint_count, variable_count))
    coefficients[:inequality_count, :dimension] = rows
    coefficients[inequality_count:, :dimension] = equalities
    coefficients[:inequality_count, dimension:first_artificial] = np.diag(
        np.where(violated, -1.0, 1.0)
    )
    basis = np.arange(dimension, dimension + constraint_count, dtype=np.int64)
    for offset, row in enumerate(
        np.concatenate((np.flatnonzero(violated), np.arange(inequality_count, constraint_count)))
    ):
        column = first_artificial + offset
        coefficients[row, column] = 1.0
        basis[row] = column
    original_coefficients = coefficients[:, :first_artificial].copy()
    original_rhs = np.concatenate((shifted_rhs, shifted_equalities))
    tableau = np.column_stack((coefficients, original_rhs))
    history: list[SimplexIteration] = []
    phase_one_status = None
    phase_two_status = None
    status = OptimizationStatus.OPTIMAL
    message = "An optimal simplex tableau was reached."

    if artificial_count:
        cost = np.zeros(variable_count)
        cost[first_artificial:] = 1.0
        tableau = _canonical_tableau(tableau, cost, basis)
        phase_one = _solve_tableau(tableau, basis, options)
        tableau, basis = phase_one.tableau, phase_one.basis
        history.extend(
            _simplex_iterations(
                phase_one.pivots,
                phase=1,
                start_iteration=0,
                lower=bounds.lower,
                coordinate_scale=coordinate_scale,
                linear=linear,
                constant=constant,
            )
        )
        phase_one_status = phase_one.status
        status, message = phase_one.status, phase_one.message
        if status is OptimizationStatus.OPTIMAL and tableau[-1, -1] > options.tolerance:
            status = OptimizationStatus.INFEASIBLE
            message = "Phase I could not reduce the sum of artificial variables to zero."
        if status is OptimizationStatus.OPTIMAL:
            # Cleanup pivots consume the same budget and are retained as phase I.
            while np.any(basis >= first_artificial):
                row = int(np.flatnonzero(basis >= first_artificial)[0])
                real_columns = np.setdiff1d(np.arange(first_artificial), basis)
                candidates = real_columns[np.abs(tableau[row, real_columns]) > options.tolerance]
                if candidates.size:
                    if len(history) >= options.max_iterations:
                        status = OptimizationStatus.MAX_ITERATIONS
                        message = "The maximum number of simplex pivots was reached during cleanup."
                        break
                    entering = int(candidates[0])
                    tableau = _pivot_tableau(tableau, row, entering)
                    basis[row] = entering
                    pivot = _pivot_snapshot(tableau, basis, dimension, entering, row)
                    history.extend(
                        _simplex_iterations(
                            (pivot,),
                            phase=1,
                            start_iteration=len(history),
                            lower=bounds.lower,
                            coordinate_scale=coordinate_scale,
                            linear=linear,
                            constant=constant,
                        )
                    )
                elif np.all(np.abs(tableau[row, :first_artificial]) <= options.tolerance):
                    tableau = np.delete(tableau, row, axis=0)
                    basis = np.delete(basis, row)
                else:
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "An artificial basic variable could not be removed."
                    break
            if status is OptimizationStatus.OPTIMAL:
                tableau = tableau[:-1, np.r_[np.arange(first_artificial), variable_count]]
    if status is OptimizationStatus.OPTIMAL:
        cost = np.zeros(tableau.shape[1] - 1)
        transformed_linear = linear * coordinate_scale
        if not np.all(np.isfinite(transformed_linear)):
            raise ValueError("simplex objective scaling exceeds finite precision.")
        objective_scale = float(np.max(np.abs(transformed_linear))) or 1.0
        cost[:dimension] = transformed_linear / objective_scale
        tableau = _canonical_tableau(tableau, cost, basis)
        phase_two_controls = replace(options, max_iterations=options.max_iterations - len(history))
        phase_two = _solve_tableau(tableau, basis, phase_two_controls)
        tableau, basis = phase_two.tableau, phase_two.basis
        history.extend(
            _simplex_iterations(
                phase_two.pivots,
                phase=2,
                start_iteration=len(history),
                lower=bounds.lower,
                coordinate_scale=coordinate_scale,
                linear=linear,
                constant=constant,
            )
        )
        phase_two_status = phase_two.status
        status, message = phase_two.status, phase_two.message
    values = _tableau_values(tableau, basis)
    candidate = values[:dimension] * coordinate_scale + bounds.lower
    if status is OptimizationStatus.OPTIMAL:
        failure = _simplex_feasibility_message(
            candidate,
            inequalities,
            rhs,
            equality_matrix,
            equality_rhs,
            bounds,
            coordinate_scale,
            options.tolerance,
        )
        reduced = tableau[-1, :-1]
        # Optimality requires both primal feasibility and a dual-feasible
        # canonical row with zero reduced costs for the explicit basis.
        if failure is None and (
            np.any(reduced[np.setdiff1d(np.arange(reduced.size), basis)] > 0.0)
            or np.any(np.abs(reduced[basis]) > options.tolerance)
        ):
            failure = "The final simplex tableau failed dual optimality verification."
        if failure is None:
            failure = _simplex_optimality_message(
                original_coefficients,
                original_rhs,
                cost,
                basis,
                values[:dimension],
                coordinate_limits / coordinate_scale,
                inequality_count,
                options.tolerance,
            )
        if failure is not None:
            status, message = OptimizationStatus.NUMERICAL_ERROR, failure

    program = LinearProgram(
        linear=linear,
        constant=constant,
        bounds=bounds,
        inequality_matrix=inequality_matrix,
        inequality_rhs=inequality_rhs,
        equality_matrix=equality_matrix,
        equality_rhs=equality_rhs,
    )
    problem = typed_program_to_problem(
        program,
        name="dense_two_phase_simplex",
        initial_design=bounds.lower,
        tolerance=options.tolerance,
    )
    return LinearProgrammingResult(
        problem=problem,
        point=candidate,
        objective_value=float(linear @ candidate + constant),
        status=status,
        success=status is OptimizationStatus.OPTIMAL,
        message=message,
        n_iterations=len(history),
        counts=EvaluationCounts(subproblems=2 if phase_one_status is not None else 1),
        initial_point=bounds.lower.copy(),
        initial_objective_value=float(linear @ bounds.lower + constant),
        history=tuple(history),
        slack_values=rhs - inequalities @ candidate,
        phase_one_status=phase_one_status,
        phase_two_status=phase_two_status,
    )


def _simplex_coordinate_limits(
    inequalities: FloatArray,
    inequality_rhs: FloatArray,
    equalities: FloatArray,
    equality_rhs: FloatArray,
    widths: FloatArray,
) -> FloatArray:
    """Recover finite movement limits implied by nonnegative-variable rows."""
    limits = widths.copy()
    for rows, rhs, is_equality in (
        (inequalities, inequality_rhs, False),
        (equalities, equality_rhs, True),
    ):
        for row, value in zip(rows, rhs, strict=True):
            if is_equality and np.all(row <= 0.0):
                row, value = -row, -value
            if value < 0.0 or not np.all(row >= 0.0):
                continue
            positive = row > 0.0
            with np.errstate(over="ignore", divide="ignore"):
                implied = np.nextafter(value / row[positive], np.inf)
            limits[positive] = np.minimum(limits[positive], implied)
    return limits


def _simplex_coordinate_scale(
    inequalities: FloatArray,
    inequality_rhs: FloatArray,
    equalities: FloatArray,
    equality_rhs: FloatArray,
    limits: FloatArray,
) -> FloatArray:
    """Scale bounded movement, with constraint-unit estimates for free columns."""
    scale = np.where(np.isfinite(limits) & (limits > 0.0), limits, 1.0)
    rows = np.vstack((inequalities, equalities))
    rhs = np.concatenate((inequality_rhs, equality_rhs))
    for column in np.flatnonzero(~np.isfinite(limits)):
        eligible = (rows[:, column] != 0.0) & (rhs != 0.0)
        with np.errstate(over="ignore", divide="ignore", under="ignore"):
            estimates = np.abs(rhs[eligible] / rows[eligible, column])
        estimates = estimates[np.isfinite(estimates) & (estimates > 0.0)]
        if estimates.size:
            scale[column] = np.max(estimates)
    return scale


def _simplex_optimality_message(
    coefficients: FloatArray,
    rhs: FloatArray,
    cost: FloatArray,
    basis: IntArray,
    point: FloatArray,
    limits: FloatArray,
    inequality_count: int,
    tolerance: float,
) -> str | None:
    """Verify an independent dual lower bound, including finite-range residuals."""
    if basis.size:
        basic_columns = coefficients[:, basis].T
        target = cost[basis]
        dual = np.linalg.lstsq(basic_columns, target, rcond=None)[0]
        # Refinement reduces rounding residuals without discarding a small
        # improving direction in an unbounded coordinate.
        for _ in range(3):
            residual = target - basic_columns @ dual
            dual += np.linalg.lstsq(basic_columns, residual, rcond=None)[0]
    else:
        dual = np.zeros(rhs.size)
    dimension = point.size
    slack_signs = np.diag(coefficients[:inequality_count, dimension:])
    invalid_sign = dual[:inequality_count] * slack_signs > 0.0
    dual[:inequality_count][invalid_sign] = 0.0
    residual_cost = cost[:dimension] - coefficients[:, :dimension].T @ dual
    if not np.all(np.isfinite(dual)) or not np.all(np.isfinite(residual_cost)):
        return "The simplex dual certificate contains nonfinite values."
    negative = residual_cost < 0.0
    if np.any(negative & ~np.isfinite(limits)):
        return "An unbounded coordinate prevents a verified simplex dual lower bound."
    dual_value = float(rhs @ dual + residual_cost[negative] @ limits[negative])
    primal_value = float(cost[:dimension] @ point)
    gap = primal_value - dual_value
    scale = max(1.0, abs(primal_value), abs(dual_value))
    if not np.isfinite(gap) or abs(gap) > tolerance * scale:
        return "The simplex primal/dual objective gap exceeds tolerance."
    return None


def _canonical_tableau(rows: FloatArray, cost: FloatArray, basis: IntArray) -> FloatArray:
    """Attach a minimization reduced-cost row to the current explicit basis."""
    objective = np.r_[-cost, 0.0]
    for row, column in enumerate(basis):
        objective += cost[column] * rows[row]
    return np.vstack((rows, objective))


def _pivot_tableau(tableau: FloatArray, leaving: int, entering: int) -> FloatArray:
    """Apply a nonzero finite Gauss--Jordan pivot without an absolute cutoff."""
    pivot = float(tableau[leaving, entering])
    if not np.isfinite(pivot) or pivot == 0.0:
        raise FloatingPointError("The selected simplex pivot is numerically zero.")
    result = tableau.copy()
    result[leaving] /= pivot
    for row in range(result.shape[0]):
        if row != leaving:
            result[row] -= result[row, entering] * result[leaving]
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("The simplex pivot produced nonfinite values.")
    return result


def _tableau_values(tableau: FloatArray, basis: IntArray) -> FloatArray:
    """Recover variable values solely from the explicit constraint-owned basis."""
    values = np.zeros(tableau.shape[1] - 1)
    values[basis] = tableau[: basis.size, -1]
    return values


def _pivot_snapshot(
    tableau: FloatArray, basis: IntArray, dimension: int, entering: int, leaving: int
) -> _TableauPivot:
    """Retain one completed pivot and its design in transformed coordinates."""
    return _TableauPivot(
        tableau.copy(),
        _tableau_values(tableau, basis)[:dimension],
        float(tableau[-1, -1]),
        entering,
        leaving,
        basis.copy(),
    )


def _solve_tableau(tableau: FloatArray, basis: IntArray, options: SimplexOptions) -> _TableauSolve:
    """Pivot with Bland's rule and one remaining budget for this phase."""
    current = tableau.copy()
    current_basis = basis.copy()
    pivots: list[_TableauPivot] = []
    # The original design occupies the columns preceding slack/artificial
    # variables. Snapshots keep all columns; the public conversion selects it.
    while True:
        improving = np.flatnonzero(current[-1, :-1] > 0.0)
        improving = np.setdiff1d(improving, current_basis)
        if not improving.size:
            return _TableauSolve(
                current,
                tuple(pivots),
                OptimizationStatus.OPTIMAL,
                "An optimal simplex tableau was reached.",
                current_basis,
            )
        if len(pivots) >= options.max_iterations:
            return _TableauSolve(
                current,
                tuple(pivots),
                OptimizationStatus.MAX_ITERATIONS,
                "The maximum number of simplex pivots was reached.",
                current_basis,
            )
        entering = int(improving[0])
        column = current[: current_basis.size, entering]
        eligible = column > 0.0
        if not np.any(eligible):
            return _TableauSolve(
                current,
                tuple(pivots),
                OptimizationStatus.UNBOUNDED,
                "No leaving row exists for an improving direction.",
                current_basis,
            )
        ratios = np.full(column.size, np.inf)
        ratios[eligible] = (
            np.maximum(current[: current_basis.size, -1][eligible], 0.0) / column[eligible]
        )
        minimum = float(np.min(ratios))
        ties = np.flatnonzero(eligible & (ratios <= minimum + options.tolerance * abs(minimum)))
        leaving = int(ties[np.argmin(current_basis[ties])])
        try:
            current = _pivot_tableau(current, leaving, entering)
        except FloatingPointError as error:
            return _TableauSolve(
                current,
                tuple(pivots),
                OptimizationStatus.NUMERICAL_ERROR,
                str(error),
                current_basis,
            )
        current_basis[leaving] = entering
        pivots.append(
            _pivot_snapshot(current, current_basis, current.shape[1] - 1, entering, leaving)
        )


def _simplex_iterations(
    pivots: tuple[_TableauPivot, ...],
    *,
    phase: int,
    start_iteration: int,
    lower: FloatArray,
    coordinate_scale: FloatArray,
    linear: FloatArray,
    constant: float,
) -> list[SimplexIteration]:
    """Convert completed pivots into public affine-objective iteration records."""
    return [
        SimplexIteration(
            iteration=start_iteration + index,
            point=pivot.design[: linear.size] * coordinate_scale + lower,
            objective_value=float(
                linear @ (pivot.design[: linear.size] * coordinate_scale + lower) + constant
            ),
            tableau=pivot.tableau,
            phase=phase,
            entering_variable=pivot.entering_variable,
            leaving_row=pivot.leaving_row,
            basis=pivot.basis,
            tableau_objective=pivot.tableau_objective,
        )
        for index, pivot in enumerate(pivots, start=1)
    ]


def _simplex_feasibility_message(
    candidate: FloatArray,
    inequality_matrix: FloatArray,
    inequality_rhs: FloatArray,
    equality_matrix: FloatArray,
    equality_rhs: FloatArray,
    bounds: Bounds,
    coordinate_scale: FloatArray,
    tolerance: float,
) -> str | None:
    """Return a scaled primal-residual failure message, if any."""

    if not np.all(np.isfinite(candidate)):
        return "The final simplex candidate contains nonfinite values."
    lower_tolerance = tolerance * (coordinate_scale + np.abs(bounds.lower) + np.abs(candidate))
    if np.any(candidate < bounds.lower - lower_tolerance):
        return "The final simplex candidate violates a lower bound."
    finite_upper = np.isfinite(bounds.upper)
    upper_tolerance = tolerance * (
        coordinate_scale[finite_upper]
        + np.abs(bounds.upper[finite_upper])
        + np.abs(candidate[finite_upper])
    )
    if np.any(candidate[finite_upper] > bounds.upper[finite_upper] + upper_tolerance):
        return "The final simplex candidate violates an upper bound."
    if inequality_matrix.size:
        residual = inequality_matrix @ candidate - inequality_rhs
        scale = tolerance * (np.abs(inequality_rhs) + np.abs(inequality_matrix) @ np.abs(candidate))
        if np.any(residual > scale):
            return "The final simplex candidate violates an inequality constraint."
    if equality_matrix.size:
        residual = np.abs(equality_matrix @ candidate - equality_rhs)
        scale = tolerance * (np.abs(equality_rhs) + np.abs(equality_matrix) @ np.abs(candidate))
        if np.any(residual > scale):
            return "The final simplex candidate violates an equality constraint."
    return None
