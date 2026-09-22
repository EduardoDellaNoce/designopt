"""Native dense two-phase simplex with retained pivot history.

Shift variables by their finite lower bounds to obtain nonnegative variables,
add slack/surplus and artificial variables as needed, and perform phase I to
find a feasible basis. Remove artificial variables, then perform phase II on
the original linear objective. Each pivot updates the tableau by Gauss--Jordan
elimination. This is a native implementation; solve_linear_program is a separate
HiGHS adapter and does not expose its internal pivots.

SimplexIteration records the post-pivot tableau, basis, entering variable,
leaving row, and phase. Its tableau objective belongs to the transformed phase
problem; the final result maps the design and objective back to the caller's
coordinates. Lower bounds must be finite; empty lower bounds mean zero. Empty
upper bounds mean no upper limit. Tableau retention and printing are independent.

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

from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point.options import _validate_integer
from designopt.point.problem import (
    BoolArray,
    Bounds,
    FloatArray,
    IntArray,
    OptimizationProblem,
)
from designopt.point.program_models import _matrix, _rhs
from designopt.point.results import (
    EvaluationCounts,
    IterationRecord,
    LinearProgrammingResult,
    OptimizationStatus,
)


@dataclass(frozen=True, slots=True)
class SimplexOptions(ImmutableArrayRecord):
    """Dense two-phase simplex controls.

    Attributes
    ----------
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Pivot/feasibility tolerance used to detect optimality and degeneracy.
    """

    max_iterations: int = 100
    tolerance: float = 1e-10

    def __post_init__(self) -> None:
        _validate_integer(self.max_iterations, "max_iterations", 1)
        if self.tolerance <= 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and positive.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True)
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
        Pivot budget, pivot tolerance, and native tableau retention/printing
        controls for the two-phase simplex implementation.

    Returns
    -------
    LinearProgrammingResult
        Optimal design/objective, slack values, phase summaries, termination
        data, and native pivot history when tableau retention is enabled.

    """

    simplex_options = SimplexOptions() if options is None else options
    coefficients = np.asarray(linear, dtype=np.float64).reshape(-1)
    if coefficients.size == 0 or not np.all(np.isfinite(coefficients)):
        raise ValueError("linear must contain at least one finite coefficient.")
    dimension = coefficients.size
    inequalities = _matrix(inequality_matrix, dimension)
    inequality_values = _rhs(inequality_rhs, inequalities.shape[0])
    equalities = _matrix(equality_matrix, dimension)
    equality_values = _rhs(equality_rhs, equalities.shape[0])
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
    lower = np.asarray(value, dtype=np.float64).reshape(-1)
    if lower.size != dimension or not np.all(np.isfinite(lower)):
        raise ValueError("simplex lower bounds must be finite and match the objective dimension.")
    return lower


def _simplex_upper_bound(value: object, dimension: int) -> FloatArray:
    """Normalize an optional simplex upper bound; empty means +infinity."""

    if value is None or np.asarray(value).size == 0:
        return np.full(dimension, np.inf, dtype=np.float64)
    upper = np.asarray(value, dtype=np.float64).reshape(-1)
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
    """Construct and solve a dense two-phase simplex tableau."""

    dimension = linear.size
    finite_upper = np.isfinite(bounds.upper)
    if np.any(finite_upper):
        upper_rows = np.eye(dimension, dtype=np.float64)[finite_upper]
        inequality_matrix = np.vstack((inequality_matrix, upper_rows))
        inequality_rhs = np.concatenate((inequality_rhs, bounds.upper[finite_upper]))
    shifted_inequality_rhs = inequality_rhs - inequality_matrix @ bounds.lower
    shifted_equality_rhs = equality_rhs - equality_matrix @ bounds.lower

    verification_equality_matrix = equality_matrix.copy()
    negative_equalities = shifted_equality_rhs < 0.0
    equality_matrix = equality_matrix.copy()
    equality_matrix[negative_equalities] *= -1.0
    shifted_equality_rhs[negative_equalities] *= -1.0

    inequality_count = inequality_matrix.shape[0]
    equality_count = equality_matrix.shape[0]
    violated = shifted_inequality_rhs < 0.0
    violated_rows = np.flatnonzero(violated)
    violated_count = violated_rows.size
    artificial_count = equality_count + violated_count

    normalized_inequalities = inequality_matrix.copy()
    normalized_inequality_rhs = shifted_inequality_rhs.copy()
    normalized_inequalities[violated] *= -1.0
    normalized_inequality_rhs[violated] *= -1.0
    slack_coefficients = np.eye(inequality_count, dtype=np.float64)
    slack_coefficients[violated] *= -1.0
    artificial_inequalities = np.zeros((inequality_count, violated_count))
    if violated_count:
        artificial_inequalities[violated_rows, np.arange(violated_count)] = 1.0

    inequality_rows = np.column_stack(
        (
            normalized_inequalities,
            slack_coefficients,
            artificial_inequalities,
            np.zeros((inequality_count, equality_count)),
            normalized_inequality_rhs,
        )
    )
    equality_rows = np.column_stack(
        (
            equality_matrix,
            np.zeros((equality_count, inequality_count + violated_count)),
            np.eye(equality_count, dtype=np.float64),
            shifted_equality_rhs,
        )
    )
    phase_two_objective = np.concatenate(
        (
            -linear,
            np.zeros(inequality_count + artificial_count),
            np.array([constant]),
        )
    )
    constraint_count = inequality_count + equality_count
    history: list[SimplexIteration] = []
    phase_one_status: OptimizationStatus | None = None
    phase_two_status: OptimizationStatus | None = None

    if artificial_count:
        phase_one_objective = np.concatenate(
            (
                np.zeros(dimension + inequality_count),
                -np.ones(artificial_count),
                np.zeros(1),
            )
        )
        tableau = np.vstack(
            (inequality_rows, equality_rows, phase_two_objective, phase_one_objective)
        )
        first_artificial = dimension + inequality_count
        for column in range(first_artificial, first_artificial + artificial_count):
            candidate_rows = np.flatnonzero(
                np.abs(tableau[:constraint_count, column]) > options.tolerance
            )
            if candidate_rows.size != 1:
                return _simplex_result(
                    linear,
                    constant,
                    inequality_matrix,
                    inequality_rhs,
                    verification_equality_matrix,
                    equality_rhs,
                    bounds,
                    tableau,
                    constraint_count,
                    inequality_count,
                    history,
                    OptimizationStatus.NUMERICAL_ERROR,
                    "An artificial variable did not identify exactly one constraint row.",
                    OptimizationStatus.NUMERICAL_ERROR,
                    None,
                    options.tolerance,
                )
            row = int(candidate_rows[0])
            factor = tableau[-1, column] / tableau[row, column]
            tableau[-1] -= factor * tableau[row]

        phase_one = _solve_tableau(
            tableau,
            dimension,
            constraint_count,
            options.max_iterations,
            options.tolerance,
        )
        history.extend(
            _simplex_iterations(
                phase_one.pivots,
                phase=1,
                start_iteration=0,
                lower=bounds.lower,
                linear=linear,
                constant=constant,
            )
        )
        tableau = phase_one.tableau
        phase_one_status = phase_one.status
        if phase_one.status is not OptimizationStatus.OPTIMAL:
            return _simplex_result(
                linear,
                constant,
                inequality_matrix,
                inequality_rhs,
                verification_equality_matrix,
                equality_rhs,
                bounds,
                tableau,
                constraint_count,
                inequality_count,
                history,
                phase_one.status,
                f"Phase I terminated before feasibility was established. {phase_one.message}",
                phase_one_status,
                None,
                options.tolerance,
            )
        if tableau[-1, -1] > options.tolerance:
            return _simplex_result(
                linear,
                constant,
                inequality_matrix,
                inequality_rhs,
                verification_equality_matrix,
                equality_rhs,
                bounds,
                tableau,
                constraint_count,
                inequality_count,
                history,
                OptimizationStatus.INFEASIBLE,
                "Phase I could not reduce the sum of artificial variables to zero.",
                phase_one_status,
                None,
                options.tolerance,
            )

        artificial_mask = np.zeros(tableau.shape[1] - 1, dtype=np.bool_)
        artificial_mask[first_artificial : first_artificial + artificial_count] = True
        tableau, constraint_count, cleanup_message = _remove_artificial_basis(
            tableau, artificial_mask, constraint_count, options.tolerance
        )
        if cleanup_message is not None:
            return _simplex_result(
                linear,
                constant,
                inequality_matrix,
                inequality_rhs,
                verification_equality_matrix,
                equality_rhs,
                bounds,
                tableau,
                constraint_count,
                inequality_count,
                history,
                OptimizationStatus.NUMERICAL_ERROR,
                cleanup_message,
                phase_one_status,
                None,
                options.tolerance,
            )
        tableau = tableau[:-1]
        tableau = tableau[:, np.concatenate((~artificial_mask, np.ones(1, dtype=np.bool_)))]
    else:
        tableau = np.vstack((inequality_rows, phase_two_objective))

    phase_two = _solve_tableau(
        tableau,
        dimension,
        constraint_count,
        options.max_iterations,
        options.tolerance,
    )
    history.extend(
        _simplex_iterations(
            phase_two.pivots,
            phase=2,
            start_iteration=len(history),
            lower=bounds.lower,
            linear=linear,
            constant=constant,
        )
    )
    phase_two_status = phase_two.status
    return _simplex_result(
        linear,
        constant,
        inequality_matrix,
        inequality_rhs,
        verification_equality_matrix,
        equality_rhs,
        bounds,
        phase_two.tableau,
        constraint_count,
        inequality_count,
        history,
        phase_two.status,
        phase_two.message,
        phase_one_status,
        phase_two_status,
        options.tolerance,
    )


def _find_basic_variables(tableau: FloatArray, tolerance: float) -> tuple[BoolArray, IntArray]:
    """Identify leftmost unit columns while assigning every row at most once."""

    coefficients = tableau[:, :-1]
    nonzero = np.abs(coefficients) > tolerance
    exactly_one = np.sum(nonzero, axis=0) == 1
    rows = np.full(coefficients.shape[1], -1, dtype=np.int64)
    eligible = np.zeros(coefficients.shape[1], dtype=np.bool_)
    for column in np.flatnonzero(exactly_one):
        row = int(np.flatnonzero(nonzero[:, column])[0])
        rows[column] = row
        eligible[column] = abs(coefficients[row, column] - 1.0) <= tolerance
    basic = np.zeros(coefficients.shape[1], dtype=np.bool_)
    assigned_rows = np.zeros(tableau.shape[0], dtype=np.bool_)
    for column in np.flatnonzero(eligible):
        row = rows[column]
        if not assigned_rows[row]:
            basic[column] = True
            assigned_rows[row] = True
    return basic, rows


def _basis_tableau(tableau: FloatArray, constraint_count: int) -> FloatArray:
    """Select constraint rows and the active objective row for basis detection."""

    return np.vstack((tableau[:constraint_count], tableau[-1:]))


def _select_pivot(
    tableau: FloatArray,
    basic: BoolArray,
    constraint_count: int,
    tolerance: float,
) -> tuple[int, int | None]:
    """Select the first maximum-coefficient entering column and minimum-ratio row."""

    nonbasic_columns = np.flatnonzero(~basic)
    objective_coefficients = tableau[-1, nonbasic_columns]
    entering = int(nonbasic_columns[int(np.argmax(objective_coefficients))])
    column = tableau[:constraint_count, entering]
    right_hand_side = tableau[:constraint_count, -1]
    if column.size == 0:
        return entering, None
    coefficient_tolerance = tolerance * max(1.0, float(np.max(np.abs(column))))
    feasibility_tolerance = tolerance * max(1.0, float(np.max(np.abs(right_hand_side))))
    eligible = (column > coefficient_tolerance) & (right_hand_side >= -feasibility_tolerance)
    ratios = np.full(right_hand_side.shape, np.inf)
    ratios[eligible] = np.maximum(right_hand_side[eligible], 0.0) / column[eligible]
    leaving = int(np.argmin(ratios))
    return (entering, None) if not np.isfinite(ratios[leaving]) else (entering, leaving)


def _pivot_tableau(
    tableau: FloatArray, leaving_row: int, entering_variable: int, tolerance: float
) -> FloatArray:
    """Apply one validated Gauss--Jordan pivot to every tableau row."""

    pivot = float(tableau[leaving_row, entering_variable])
    if not np.isfinite(pivot) or abs(pivot) <= tolerance:
        raise FloatingPointError("The selected simplex pivot is numerically zero.")
    result = tableau.copy()
    result[leaving_row] /= pivot
    for row in range(result.shape[0]):
        if row != leaving_row:
            result[row] -= result[row, entering_variable] * result[leaving_row]
    return result


def _solve_tableau(
    tableau: FloatArray,
    dimension: int,
    constraint_count: int,
    max_iterations: int,
    tolerance: float,
) -> _TableauSolve:
    """Pivot one tableau phase to optimality or explicit termination."""

    current = tableau.copy()
    pivots: list[_TableauPivot] = []
    while True:
        if constraint_count:
            basic, _ = _find_basic_variables(_basis_tableau(current, constraint_count), tolerance)
        else:
            basic = np.zeros(current.shape[1] - 1, dtype=np.bool_)
        nonbasic_objective = current[-1, :-1][~basic]
        if not np.any(nonbasic_objective > tolerance):
            return _TableauSolve(
                current,
                tuple(pivots),
                OptimizationStatus.OPTIMAL,
                "An optimal simplex tableau was reached.",
            )
        if len(pivots) >= max_iterations:
            return _TableauSolve(
                current,
                tuple(pivots),
                OptimizationStatus.MAX_ITERATIONS,
                "The maximum number of simplex pivots was reached.",
            )
        entering, leaving = _select_pivot(current, basic, constraint_count, tolerance)
        if leaving is None:
            return _TableauSolve(
                current,
                tuple(pivots),
                OptimizationStatus.UNBOUNDED,
                "No leaving row exists for an improving direction.",
            )
        try:
            current = _pivot_tableau(current, leaving, entering, tolerance)
        except FloatingPointError as error:
            return _TableauSolve(
                current,
                tuple(pivots),
                OptimizationStatus.NUMERICAL_ERROR,
                str(error),
            )
        post_basis, _ = _find_basic_variables(_basis_tableau(current, constraint_count), tolerance)
        values = _tableau_values(current, constraint_count, tolerance)
        pivots.append(
            _TableauPivot(
                tableau=current.copy(),
                design=values[:dimension].copy(),
                tableau_objective=float(current[-1, -1]),
                entering_variable=entering,
                leaving_row=leaving,
                basis=np.flatnonzero(post_basis).astype(np.int64),
            )
        )


def _tableau_values(tableau: FloatArray, constraint_count: int, tolerance: float) -> FloatArray:
    """Recover all basic variable values from constraint rows."""

    basis_tableau = _basis_tableau(tableau, constraint_count)
    basic, rows = _find_basic_variables(basis_tableau, tolerance)
    values = np.zeros(tableau.shape[1] - 1, dtype=np.float64)
    for column in np.flatnonzero(basic):
        values[column] = tableau[rows[column], -1]
    return values


def _remove_artificial_basis(
    tableau: FloatArray,
    artificial: BoolArray,
    constraint_count: int,
    tolerance: float,
) -> tuple[FloatArray, int, str | None]:
    """Pivot zero artificial basics out, deleting only genuinely redundant rows."""

    current = tableau.copy()
    artificial_columns = np.flatnonzero(artificial)
    real_columns = np.flatnonzero(~artificial)
    while True:
        basic, rows = _find_basic_variables(_basis_tableau(current, constraint_count), tolerance)
        basic_artificial = artificial_columns[basic[artificial_columns]]
        if basic_artificial.size == 0:
            return current, constraint_count, None
        artificial_column = int(basic_artificial[0])
        row = int(rows[artificial_column])
        if abs(current[row, -1]) > tolerance:
            return (
                current,
                constraint_count,
                "A positive artificial basic variable remained after Phase I.",
            )
        nonbasic_real = real_columns[~basic[real_columns]]
        pivot_candidates = nonbasic_real[np.abs(current[row, nonbasic_real]) > tolerance]
        if pivot_candidates.size:
            current = _pivot_tableau(current, row, int(pivot_candidates[0]), tolerance)
        elif np.all(np.abs(current[row, real_columns]) <= tolerance):
            current = np.delete(current, row, axis=0)
            constraint_count -= 1
        else:
            return (
                current,
                constraint_count,
                "An artificial basic variable could not be removed without losing the basis.",
            )


def _simplex_iterations(
    pivots: tuple[_TableauPivot, ...],
    *,
    phase: int,
    start_iteration: int,
    lower: FloatArray,
    linear: FloatArray,
    constant: float,
) -> list[SimplexIteration]:
    """Convert internal pivot snapshots to the shared optimization trace contract."""

    return [
        SimplexIteration(
            iteration=start_iteration + index,
            point=pivot.design + lower,
            objective_value=float(linear @ (pivot.design + lower) + constant),
            tableau=pivot.tableau,
            phase=phase,
            entering_variable=pivot.entering_variable,
            leaving_row=pivot.leaving_row,
            basis=pivot.basis,
            tableau_objective=pivot.tableau_objective,
        )
        for index, pivot in enumerate(pivots, start=1)
    ]


def _simplex_result(
    linear: FloatArray,
    constant: float,
    inequality_matrix: FloatArray,
    inequality_rhs: FloatArray,
    equality_matrix: FloatArray,
    equality_rhs: FloatArray,
    bounds: Bounds,
    tableau: FloatArray,
    constraint_count: int,
    slack_count: int,
    history: list[SimplexIteration],
    status: OptimizationStatus,
    message: str,
    phase_one_status: OptimizationStatus | None,
    phase_two_status: OptimizationStatus | None,
    tolerance: float,
) -> LinearProgrammingResult:
    """Extract, verify, and package a tableau solution."""

    values = _tableau_values(tableau, constraint_count, tolerance)
    candidate = values[: linear.size] + bounds.lower
    objective = float(linear @ candidate + constant)
    slack = values[linear.size : linear.size + slack_count]
    final_status = status
    final_message = message
    if status is OptimizationStatus.OPTIMAL:
        feasibility_message = _simplex_feasibility_message(
            candidate,
            inequality_matrix,
            inequality_rhs,
            equality_matrix,
            equality_rhs,
            bounds,
            tolerance,
        )
        if feasibility_message is not None:
            final_status = OptimizationStatus.NUMERICAL_ERROR
            final_message = feasibility_message

    def objective_callback(points: FloatArray) -> FloatArray:
        """Evaluate the quadratic objective for the solver.

        Parameters
        ----------
        points : FloatArray
            Sample-major design points to evaluate.

        Returns
        -------
        ndarray of shape (n_samples,)
            Linear objective ``points @ linear + constant`` for every row.

        """
        return np.asarray(points @ linear + constant, dtype=np.float64)

    problem = OptimizationProblem(
        objective=objective_callback,
        initial_design=bounds.lower,
        bounds=bounds,
        name="dense_two_phase_simplex",
    )
    return LinearProgrammingResult(
        problem=problem,
        point=candidate,
        objective_value=objective,
        status=final_status,
        success=final_status is OptimizationStatus.OPTIMAL,
        message=final_message,
        n_iterations=len(history),
        counts=EvaluationCounts(subproblems=2 if phase_one_status is not None else 1),
        initial_point=bounds.lower.copy(),
        initial_objective_value=float(linear @ bounds.lower + constant),
        history=tuple(history),
        slack_values=slack.copy(),
        phase_one_status=phase_one_status,
        phase_two_status=phase_two_status,
    )


def _simplex_feasibility_message(
    candidate: FloatArray,
    inequality_matrix: FloatArray,
    inequality_rhs: FloatArray,
    equality_matrix: FloatArray,
    equality_rhs: FloatArray,
    bounds: Bounds,
    tolerance: float,
) -> str | None:
    """Return a scaled primal-residual failure message, if any."""

    if not np.all(np.isfinite(candidate)):
        return "The final simplex candidate contains nonfinite values."
    lower_tolerance = tolerance * (1.0 + np.abs(bounds.lower) + np.abs(candidate))
    if np.any(candidate < bounds.lower - lower_tolerance):
        return "The final simplex candidate violates a lower bound."
    finite_upper = np.isfinite(bounds.upper)
    upper_tolerance = tolerance * (
        1.0 + np.abs(bounds.upper[finite_upper]) + np.abs(candidate[finite_upper])
    )
    if np.any(candidate[finite_upper] > bounds.upper[finite_upper] + upper_tolerance):
        return "The final simplex candidate violates an upper bound."
    if inequality_matrix.size:
        residual = inequality_matrix @ candidate - inequality_rhs
        scale = tolerance * (
            1.0 + np.abs(inequality_rhs) + np.abs(inequality_matrix) @ np.abs(candidate)
        )
        if np.any(residual > scale):
            return "The final simplex candidate violates an inequality constraint."
    if equality_matrix.size:
        residual = np.abs(equality_matrix @ candidate - equality_rhs)
        scale = tolerance * (
            1.0 + np.abs(equality_rhs) + np.abs(equality_matrix) @ np.abs(candidate)
        )
        if np.any(residual > scale):
            return "The final simplex candidate violates an equality constraint."
    return None
