"""Solve linear programs with Python dense two-phase simplex and retain every completed pivot.

Accept affine (linear terms plus a constant) coefficients, constraint rows, and design bounds.
Require finite lower bounds. Empty lower bounds mean zero; empty upper bounds mean no upper limit.
Return the candidate in caller coordinates, its objective, slack, phase status, and pivot history.
Slack uses the layout of the HiGHS adapter: inequality rows, then x - lower and upper - x for every
variable. One max_iterations budget covers Phase I, artificial-basis cleanup, and Phase II.

Shift variables by their lower bounds and scale their movement to create nonnegative transformed
variables. Add slack, surplus, and artificial variables as the constraint signs require. Phase I
minimizes artificial variables to construct a feasible basis. Cleanup removes artificial basic
variables, and Phase II minimizes the original linear objective. A basis selects the variables
determined by the constraint equations. Each Gauss--Jordan pivot replaces one basic variable while
preserving those equations. Bland's rule selects eligible variable indices to control cycling in
degenerate problems. Verify primal feasibility and an independent dual lower bound before reporting
optimality.

SimplexIteration retains the transformed post-pivot tableau, basis, entering column, leaving row,
and phase. Its tableau objective belongs to the transformed phase model; its public objective uses
the caller's model. Dense tableau storage grows with constraint, variable, and completed-pivot
counts. The separate solve_linear_program adapter uses HiGHS and exposes no internal pivot history.

A tableau is a coefficient table for constraints and the current objective.
Slack is unused inequality allowance; surplus measures excess in a reversed inequality.
Artificial variables temporarily provide a starting basis.
Degeneracy permits a basis change with no design movement.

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
from numpy.typing import ArrayLike

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, IntArray, as_float_array
from designopt.core.validation import validate_integer
from designopt.point.problem import (
    Bounds,
    _as_real_scalar,
    _constraint_matrix,
    _constraint_rhs,
    _normalize_real_fields,
)
from designopt.point.program_models import LinearProgram, typed_program_to_problem
from designopt.point.results import (
    EvaluationCounts,
    IterationRecord,
    LinearProgrammingResult,
    OptimizationStatus,
)


@dataclass(frozen=True, slots=True, eq=False)
class SimplexOptions(ImmutableArrayRecord):
    """Configure the Python dense two-phase simplex method.

    Default to 100 total pivots and tolerance=1e-10. Allow zero pivots; all phases and
    artificial-basis cleanup share the supplied budget. Apply relative scaled feasibility and
    dual-certificate checks. Keep every positive nonbasic reduced cost eligible for improvement,
    including small resolved coefficients.

    A reduced cost is the objective-change coefficient after eliminating basic variables.
    The primal candidate must satisfy the original constraints.
    A dual certificate supplies an independent objective lower bound.

    Attributes
    ----------
    max_iterations : int
        Maximum total pivots across both phases and artificial-basis cleanup. A nonnegative integer.
    tolerance : float
        Relative primal/dual certificate tolerance after coordinate and row scaling.
        Positive nonbasic reduced costs are never discarded by this tolerance.
    """

    max_iterations: int = 100
    tolerance: float = 1e-10

    def __post_init__(self) -> None:
        """Validate the shared pivot budget and the certificate tolerance.

        Permit zero pivots and require a positive finite tolerance.
        The budget covers both phases; the tolerance qualifies rounded primal and dual evidence.

        Raises
        ------
        TypeError
            If the pivot budget is not an integer.
        ValueError
            If the pivot budget or certificate tolerance is invalid.
        """
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.tolerance <= 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and positive.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SimplexIteration(IterationRecord):
    """Record one completed Gauss--Jordan simplex pivot.

    Store the transformed tableau and basis after the pivot, with zero-based (first index is 0)
    entering and leaving indices. The public point and objective use original design coordinates.
    tableau_objective belongs to the transformed feasibility or optimization phase. This distinction
    preserves the meaning of the auxiliary Phase I objective.

    A tableau is a coefficient table.
    Its basis lists variables currently determined by constraint rows.
    The ratio test chooses the limiting row before an entering variable would make a basic variable
    negative.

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
    """Store one internal post-pivot tableau and basis snapshot.

    Copy the transformed design, objective, entering column, and leaving row.
    The public history conversion later maps these coordinates to the caller's
    model.
    """

    tableau: FloatArray
    design: FloatArray
    tableau_objective: float
    entering_variable: int
    leaving_row: int
    basis: IntArray


@dataclass(frozen=True, slots=True)
class _TableauSolve:
    """Store the endpoint and completed pivots from one simplex phase.

    Return the final tableau, explicit basis, status, and diagnostic message together. The outer
    solver uses completed-pivot counts to enforce the shared phase budget.
    """

    tableau: FloatArray
    pivots: tuple[_TableauPivot, ...]
    status: OptimizationStatus
    message: str
    basis: IntArray


def simplex(
    linear: ArrayLike,
    constant: float,
    inequality_matrix: ArrayLike | None,
    inequality_rhs: ArrayLike | None,
    equality_matrix: ArrayLike | None,
    equality_rhs: ArrayLike | None,
    lower: ArrayLike | None,
    upper: ArrayLike | None,
    *,
    options: SimplexOptions | None = None,
) -> LinearProgrammingResult:
    """Solve a linear program (LP) and retain its Python dense tableau pivots.

    Normalize affine (linear terms plus a constant) coefficients and optional constraints before the
    two-phase solve. Empty lower bounds mean zero; empty upper bounds mean positive infinity. Use
    finite lower bounds and the supplied SimplexOptions or its defaults. Return original-coordinate
    designs and objectives with separate phase and termination evidence. Artificial variables
    construct feasibility before optimization of the original objective. Every completed
    Gauss--Jordan pivot is retained as a SimplexIteration.

    A tableau is the constraint and objective coefficient table.
    A basis selects variables determined by the constraint equations.
    A pivot exchanges one selected variable while preserving those equations.
    The dual lower bound provides an independent objective limit for checking optimality.

    Parameters
    ----------
    linear : array_like
        One objective coefficient per design variable.
    constant : float
        Finite additive objective offset, excluded from pivot decisions but included
        in ``objective_value``.
    inequality_matrix : array_like or None
        Inequality coefficient matrix with one constraint per row.
    inequality_rhs : array_like or None
        Right-hand side corresponding to inequality rows.
    equality_matrix : array_like or None
        Equality coefficient matrix with one constraint per row.
    equality_rhs : array_like or None
        Right-hand side corresponding to equality rows.
    lower : array_like or None
        Per-variable lower bounds. None or an empty array means zero.
    upper : array_like or None
        Per-variable upper bounds. None or an empty array means positive infinity.
    options : SimplexOptions | None
        One shared pivot budget across phase I, artificial-basis cleanup and
        phase II, plus relative scaled-tableau optimality/feasibility tolerance.

    Returns
    -------
    LinearProgrammingResult
        Returned design/objective, slack values, phase summaries, termination
        data, and the complete Python pivot history. ``slack_values`` uses the layout of
        :func:`solve_linear_program`: ``b - A @ x`` for each inequality row, then ``x - lower``
        and ``upper - x`` for each variable. An infinite upper bound gives an infinite entry.
        ``phase_one_status`` is None when no artificial variables are needed, and
        ``phase_two_status`` is None when Phase I or the artificial-basis cleanup does not end
        at a feasible basis.
    """

    simplex_options = SimplexOptions() if options is None else options
    coefficients = as_float_array(linear, name="linear").reshape(-1)
    if coefficients.size == 0 or not np.all(np.isfinite(coefficients)):
        raise ValueError("linear must contain at least one finite coefficient.")
    constant = _as_real_scalar(constant, name="constant")
    if not np.isfinite(constant):
        raise ValueError("constant must be finite.")
    dimension = coefficients.size
    inequalities = _constraint_matrix(inequality_matrix, dimension, "inequality_matrix")
    inequality_values = _constraint_rhs(inequality_rhs, inequalities.shape[0], "inequality_rhs")
    equalities = _constraint_matrix(equality_matrix, dimension, "equality_matrix")
    equality_values = _constraint_rhs(equality_rhs, equalities.shape[0], "equality_rhs")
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


def _simplex_lower_bound(value: ArrayLike | None, dimension: int) -> FloatArray:
    """Return one finite lower bound per objective coordinate.

    If value is None or empty, return zeros of length dimension. Otherwise, flatten its real values
    and reject an incorrect length or NaN or infinite bound. The lower-bound shift defines
    nonnegative simplex decision coordinates.

    Parameters
    ----------
    value : ArrayLike | None
        Lower bounds, or None or an empty array for zero lower bounds.
    dimension : int
        Number of design variables.

    Returns
    -------
    FloatArray
        Finite lower bounds, shape (dimension,).

    Raises
    ------
    ValueError
        The bounds have another length or hold NaN or infinity.
    """

    if value is None or np.asarray(value).size == 0:
        return np.zeros(dimension, dtype=np.float64)
    lower = as_float_array(value, name="bound").reshape(-1)
    if lower.size != dimension or not np.all(np.isfinite(lower)):
        raise ValueError("simplex lower bounds must be finite and match the objective dimension.")
    return lower


def _simplex_upper_bound(value: ArrayLike | None, dimension: int) -> FloatArray:
    """Return one upper bound per objective coordinate.

    If value is None or empty, return positive infinity for each coordinate. Otherwise, flatten its
    real values and reject an incorrect length, NaN, or negative infinity. Infinite upper bounds
    leave the corresponding simplex coordinate unrestricted above.

    Parameters
    ----------
    value : ArrayLike | None
        Upper bounds, or None or an empty array for no upper bounds.
    dimension : int
        Number of design variables.

    Returns
    -------
    FloatArray
        Upper bounds, shape (dimension,); finite values or positive infinity.

    Raises
    ------
    ValueError
        The bounds have another length or hold NaN or negative infinity.
    """

    if value is None or np.asarray(value).size == 0:
        return np.full(dimension, np.inf, dtype=np.float64)
    upper = as_float_array(value, name="bound").reshape(-1)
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
    """Solve the normalized linear model and return the original-coordinate result.

    Scale coordinates and rows, add slack/artificial variables, and construct an explicit
    constraint-row basis. Share the pivot budget across Phase I, cleanup, and Phase II. Return every
    completed pivot and phase status, including failure or an exhausted budget. Independent
    feasibility and dual lower-bound checks qualify apparent optimality.

    The model is: minimize ``linear @ x + constant`` subject to ``inequality_matrix @ x <=
    inequality_rhs``, ``equality_matrix @ x == equality_rhs``, and ``lower <= x <= upper``.
    Finite upper bounds become extra inequality rows inside the tableau.

    Parameters
    ----------
    linear : FloatArray
        Objective coefficients, shape (n_variables,).
    constant : float
        Objective constant.
    inequality_matrix, inequality_rhs : FloatArray
        Inequality rows, shape (n_inequalities, n_variables), and right-hand sides.
    equality_matrix, equality_rhs : FloatArray
        Equality rows, shape (n_equalities, n_variables), and right-hand sides.
    bounds : Bounds
        Finite lower bounds and finite or infinite upper bounds.
    options : SimplexOptions
        Shared pivot budget and relative tolerance.

    Returns
    -------
    LinearProgrammingResult
        Candidate in caller coordinates, objective, status, phase statuses, slack, and every
        completed pivot. Success requires OPTIMAL after the feasibility and dual checks.

    Raises
    ------
    ValueError
        Coordinate scaling of the rows or the objective leaves the float64 range.
    """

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
    # Scale by coefficient magnitude. Exclude the right-hand side. Thus 1e-12*x <= 1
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
            # Count cleanup pivots against the shared budget. Record them as Phase I pivots.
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
        # Check primal feasibility and dual feasibility before declaring an optimum.
        # The canonical objective row must have zero reduced costs for basis variables.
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
        # Report slack in the shared caller layout: inequality rows, then x - lower and
        # upper - x for every variable. The tableau rows for finite upper bounds are internal.
        slack_values=np.concatenate(
            (
                inequality_rhs - inequality_matrix @ candidate,
                candidate - bounds.lower,
                bounds.upper - candidate,
            )
        ),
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
    """Bound nonnegative coordinate movement from widths and eligible constraint rows.

    For a nonnegative row and nonnegative right-hand side, use each positive
    coefficient's implied coordinate limit.
    Flip nonpositive equality rows before this check.
    Round an implied limit upward to avoid excluding a feasible boundary through
    rounding.

    For a row ``a @ y <= b`` with ``a >= 0``, ``b >= 0``, and ``y >= 0``, each coordinate with
    ``a_i > 0`` satisfies ``y_i <= b / a_i``.

    Parameters
    ----------
    inequalities, inequality_rhs : FloatArray
        Inequality rows and right-hand sides in shifted coordinates ``y = x - lower``.
    equalities, equality_rhs : FloatArray
        Equality rows and right-hand sides in shifted coordinates.
    widths : FloatArray
        Bound widths ``upper - lower``, shape (n_variables,); infinite for no upper bound.

    Returns
    -------
    FloatArray
        Nonnegative movement limit per coordinate, shape (n_variables,); infinite when no width
        or eligible row limits the coordinate.
    """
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
    """Return positive decision-coordinate scales from movement and constraint magnitudes.

    Use finite positive movement limits when available, otherwise start with unit scale. For an
    unbounded coordinate, use the largest finite positive right-hand-side/coefficient magnitude
    estimate. This scaling preserves small coefficients that can cause substantial movement or
    objective change.

    Parameters
    ----------
    inequalities, inequality_rhs : FloatArray
        Inequality rows and right-hand sides in shifted coordinates.
    equalities, equality_rhs : FloatArray
        Equality rows and right-hand sides in shifted coordinates.
    limits : FloatArray
        Movement limits from ``_simplex_coordinate_limits``, shape (n_variables,).

    Returns
    -------
    FloatArray
        Positive finite scale per coordinate, shape (n_variables,). The transformed coordinate
        is ``(x - lower) / scale``.
    """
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
    """Return a dual-certificate failure message, or None when the objective gap is acceptable.

    Recover dual multipliers from the explicit basis and refine their linear residuals. Correct
    inequality multiplier signs and bound residual gains using finite coordinate limits. Reject NaN
    or infinite evidence or an unresolved gain on an unbounded coordinate. Compare the primal and
    dual objectives with the configured relative tolerance.

    The primal objective is the candidate value.
    The dual objective is a lower bound derived from constraint multipliers.
    Their difference measures the remaining possible improvement.
    The gap passes when it is finite and ``abs(gap)`` is at most ``tolerance * max(1,
    abs(primal), abs(dual))``.

    Parameters
    ----------
    coefficients : FloatArray
        Scaled constraint rows with design and slack columns, shape (n_rows, n_columns).
    rhs : FloatArray
        Scaled right-hand sides, shape (n_rows,).
    cost : FloatArray
        Scaled Phase II cost of every column.
    basis : IntArray
        Final basic column per remaining row.
    point : FloatArray
        Candidate in transformed design coordinates, shape (n_variables,).
    limits : FloatArray
        Transformed movement limits, shape (n_variables,); infinite entries are allowed.
    inequality_count : int
        Number of inequality rows, which own the slack columns.
    tolerance : float
        Nonnegative relative tolerance.

    Returns
    -------
    str | None
        Failure message, or None when the dual lower bound certifies the candidate value.
    """
    if basis.size:
        basic_columns = coefficients[:, basis].T
        target = cost[basis]
        dual = np.linalg.lstsq(basic_columns, target, rcond=None)[0]
        # Refine the solution to reduce rounding residuals.
        # Retain small improving directions in coordinates without upper bounds.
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
    """Append the reduced-cost objective row for the supplied explicit basis.

    Start with negative minimization costs and eliminate basic-column costs with constraint rows.
    Positive nonbasic entries then indicate objective-improving entering variables.

    Reduced costs are objective-change coefficients after eliminating basic variables.
    A basic variable belongs to the selected constraint basis.

    Parameters
    ----------
    rows : FloatArray
        Constraint rows with the right-hand side as the last column, shape
        (n_rows, n_columns + 1).
    cost : FloatArray
        Minimization cost per column, shape (n_columns,).
    basis : IntArray
        Basic column of each row, shape (n_rows,).

    Returns
    -------
    FloatArray
        Tableau with the reduced-cost row appended, shape (n_rows + 1, n_columns + 1). Its last
        entry is the current objective value of the basis.
    """
    objective = np.r_[-cost, 0.0]
    for row, column in enumerate(basis):
        objective += cost[column] * rows[row]
    return np.vstack((rows, objective))


def _pivot_tableau(tableau: FloatArray, leaving: int, entering: int) -> FloatArray:
    """Return a copied tableau after one Gauss--Jordan pivot.

    Require the selected pivot to be finite and nonzero without an absolute magnitude cutoff.
    Normalize its row and eliminate its column from all other rows. Reject NaN or infinite results
    because they cannot represent a reliable equivalent constraint system.

    Parameters
    ----------
    tableau : FloatArray
        Current tableau, including the objective row.
    leaving : int
        Pivot row.
    entering : int
        Pivot column.

    Returns
    -------
    FloatArray
        New finite tableau with a unit pivot and zeros elsewhere in the pivot column.

    Raises
    ------
    FloatingPointError
        The pivot is zero or not finite, or the result holds NaN or infinity.
    """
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
    """Recover variable values from the explicit basis and right-hand side.

    Initialize nonbasic values to zero and assign each basic column its constraint-row value.
    Objective rows do not own basic variables.

    Parameters
    ----------
    tableau : FloatArray
        Tableau with the right-hand side as the last column.
    basis : IntArray
        Basic column of each constraint row.

    Returns
    -------
    FloatArray
        Value of every tableau variable, shape (n_columns,).
    """
    values = np.zeros(tableau.shape[1] - 1)
    values[basis] = tableau[: basis.size, -1]
    return values


def _pivot_snapshot(
    tableau: FloatArray, basis: IntArray, dimension: int, entering: int, leaving: int
) -> _TableauPivot:
    """Copy one completed pivot into an internal history record.

    Retain the full tableau and basis with the first dimension transformed design coordinates.
    Record entering/leaving indices and the transformed tableau objective for later public
    conversion.

    Parameters
    ----------
    tableau : FloatArray
        Tableau after the pivot.
    basis : IntArray
        Basis after the pivot.
    dimension : int
        Number of leading variable columns to keep as the design.
    entering, leaving : int
        Entering column and leaving row of the pivot.

    Returns
    -------
    _TableauPivot
        Independent copy of the pivot state.
    """
    return _TableauPivot(
        tableau.copy(),
        _tableau_values(tableau, basis)[:dimension],
        float(tableau[-1, -1]),
        entering,
        leaving,
        basis.copy(),
    )


def _solve_tableau(tableau: FloatArray, basis: IntArray, options: SimplexOptions) -> _TableauSolve:
    """Pivot one simplex phase until optimality, unboundedness, numerical failure, or its budget.

    Select the smallest-index positive nonbasic reduced cost as the entering variable. Use positive
    entering-column coefficients for the ratio test and Bland's index rule for ties. Return the
    endpoint, explicit basis, and all completed pivots. The index rule limits cycling for degenerate
    exact-arithmetic simplex problems.

    A reduced cost measures objective change for a nonbasic variable.
    The ratio test chooses the first row that would block its increase.
    Degeneracy allows a basis change without moving the represented design.

    Parameters
    ----------
    tableau : FloatArray
        Canonical tableau with the reduced-cost row last.
    basis : IntArray
        Basic column of each constraint row.
    options : SimplexOptions
        Pivot budget of this phase and the relative ratio-tie tolerance.

    Returns
    -------
    _TableauSolve
        Final tableau, completed pivots, status (OPTIMAL, MAX_ITERATIONS, UNBOUNDED, or
        NUMERICAL_ERROR), message, and basis.
    """
    current = tableau.copy()
    current_basis = basis.copy()
    pivots: list[_TableauPivot] = []
    # Design-variable columns precede slack and artificial-variable columns.
    # Retain all columns in snapshots. Select design columns for the public result.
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
    """Map completed internal pivots to public simplex iteration records.

    Apply lower + coordinate_scale*design to each transformed design. Evaluate its original linear
    objective, and retain the phase tableau and pivot indices. Offset iteration numbers by the
    pivots completed in earlier phases.

    Parameters
    ----------
    pivots : tuple[_TableauPivot, ...]
        Completed pivots of one phase, in order.
    phase : int
        Phase number, 1 or 2.
    start_iteration : int
        Number of pivots completed before this phase.
    lower, coordinate_scale : FloatArray
        Coordinate shift and scale, shape (n_variables,).
    linear : FloatArray
        Original objective coefficients, shape (n_variables,).
    constant : float
        Original objective constant.

    Returns
    -------
    list[SimplexIteration]
        One record per pivot, numbered from ``start_iteration + 1``.
    """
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
    """Return a final primal-feasibility failure message, or None when all checks pass.

    Require a finite candidate and check its bounds and affine (linear terms plus a constant)
    constraint residuals. Scale bound tolerances by coordinate/design magnitudes and row tolerances
    by the arithmetic terms. These checks account for rounding while preserving the caller's
    physical coordinates.

    A bound allowance is ``tolerance * (scale + abs(bound) + abs(x))``. A row allowance is
    ``tolerance * (abs(rhs) + abs(A) @ abs(x))``.

    Parameters
    ----------
    candidate : FloatArray
        Design in caller coordinates, shape (n_variables,).
    inequality_matrix, inequality_rhs : FloatArray
        Inequality rows, including rows for finite upper bounds, and right-hand sides.
    equality_matrix, equality_rhs : FloatArray
        Equality rows and right-hand sides.
    bounds : Bounds
        Variable bounds.
    coordinate_scale : FloatArray
        Positive coordinate scales, shape (n_variables,).
    tolerance : float
        Nonnegative relative tolerance.

    Returns
    -------
    str | None
        Message for the first failed check, or None when the candidate is feasible within the
        allowances.
    """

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
