# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Solve linear programs with Python dense two-phase simplex and retain every completed pivot.

The solver accepts affine (linear terms plus a constant) coefficients, constraint rows, and
design bounds. Empty lower bounds mean zero; empty upper bounds mean no upper limit. A lower
bound of -inf makes its coordinate free below (see Free coordinates). The solver returns the
candidate in caller coordinates, its objective, slack, phase status, and pivot history. Slack
uses the layout of the HiGHS adapter: inequality rows, then x - lower and upper - x for every
variable. One max_iterations budget covers Phase I, artificial-basis cleanup, and Phase II.

The solver builds and solves the tableau in these steps:

1. It scales each coordinate by its finite positive bound width. Then it shifts the coordinate by
   its scaled lower bound to create nonnegative transformed variables ``z = x / s - lower / s``.
   A coordinate without a finite positive width keeps the scale one. The attainable-gain rule
   below keeps small slopes over unbounded ranges material.
2. It adds slack, surplus, and artificial variables as the constraint signs require.
3. Phase I minimizes artificial variables to construct a feasible basis. Cleanup removes
   artificial basic variables. Phase II minimizes the original linear objective.

A basis selects the variables determined by the constraint equations. Each Gauss--Jordan pivot
replaces one basic variable while preserving those equations.

A nonbasic column improves the objective only when its reduced cost is material. A reduced cost
is material in either of two cases. It is larger than tolerance times the largest reduced-cost
magnitude. Or it can change the objective by more than tolerance times max(1, |objective|) before
a row blocks it. A positive reduced cost on an unblocked column is always material. The default
Dantzig rule enters the largest material reduced cost. The Bland rule enters the lowest-index
material column and breaks ratio ties by the lowest-index basic variable, which prevents repeated
bases in exact arithmetic.

The solver verifies primal feasibility and an independent dual lower bound before it reports
optimality. Every run that reaches Phase II reports its primal feasibility check in
``feasible``.

Free coordinates
----------------
The tableau needs nonnegative variables. A finite lower bound l shifts its coordinate to x - l >= 0.
A coordinate with lower bound -inf has no such shift, so the solver writes it as x = x_plus -
x_minus with x_plus >= 0 and x_minus >= 0. This is the textbook variable split. A finite upper
bound u of a free coordinate becomes the inequality row x_plus - x_minus <= u. The solver solves
this split problem and maps every candidate back with x = x_plus - x_minus. The split keeps the
feasible set and every objective value. Both parts of one coordinate cannot both be basic, because
their columns are exact negatives, so the map back is exact. Saved tableaus and bases then belong to
the split problem: the x_minus columns follow the design columns, and the free-coordinate upper
rows follow the supplied inequality rows. Each split adds one tableau column.

SimplexIteration retains the transformed post-pivot tableau, basis, entering column, leaving row,
and phase. Its tableau objective belongs to the transformed phase model; its public objective uses
the caller's model. Dense tableau storage grows with constraint, variable, and completed-pivot
counts. The separate solve_linear_program adapter uses HiGHS and exposes no internal pivot history.

A tableau is a coefficient table for constraints and the current objective.
Slack is unused inequality allowance; surplus measures excess in a reversed inequality.
Artificial variables temporarily provide a starting basis.
Degeneracy permits a basis change with no design movement.
A reduced cost is the objective-change coefficient of a nonbasic variable.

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

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from designopt.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
)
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

    The defaults are 100 total pivots, tolerance=1e-10, and the Dantzig pivot rule. The solver
    allows zero pivots; all phases and artificial-basis cleanup share the supplied budget. It
    applies relative scaled feasibility and dual-certificate checks. It pivots only on material
    reduced costs.

    A reduced cost is the objective-change coefficient after eliminating basic variables. A positive
    reduced cost is material in either of two cases. It exceeds ``tolerance`` times the largest
    reduced-cost magnitude of the phase. Or the largest step that the ratio test allows changes the
    objective by more than ``tolerance * max(1, |objective|)``. Here the objective is in caller
    units and excludes the additive constant, so a constant offset cannot change a pivot. A positive
    reduced cost on a column that no row blocks is always material, because its gain has no limit.
    This materiality rule avoids pivots on rounding-level reduced costs and keeps small slopes over
    wide ranges. The primal candidate must satisfy the original constraints. A dual certificate
    supplies an independent objective lower bound.

    The pivot rule is a tradeoff. The Dantzig rule usually needs fewer pivots, but in a degenerate
    problem it can repeat a basis (cycling). The Bland rule prevents repeated bases in exact
    arithmetic, but it can make smaller gains and need more pivots. Floating-point tolerances
    limit both guarantees.

    Attributes
    ----------
    max_iterations : int
        Maximum total pivots across both phases and artificial-basis cleanup. A nonnegative integer.
    tolerance : float
        Positive finite relative tolerance. It sets the reduced-cost materiality threshold, the
        ratio-tie allowance, and the primal/dual certificate accuracy after coordinate and row
        scaling.
    pivot_rule : {'dantzig', 'bland'}
        Entering and leaving rule. ``'dantzig'`` (default) enters the column with the largest
        material reduced cost and breaks ratio ties by the lowest row. ``'bland'`` enters the
        lowest-index material column and breaks ratio ties by the lowest-index basic variable.
    """

    max_iterations: int = 100
    tolerance: float = 1e-10
    pivot_rule: Literal["dantzig", "bland"] = "dantzig"

    def __post_init__(self) -> None:
        """Validate the shared pivot budget, the certificate tolerance, and the pivot rule.

        The method permits zero pivots and requires a positive finite tolerance.
        The budget covers both phases; the tolerance qualifies rounded primal and dual evidence.

        No explicit inputs. The initialized fields are documented on :class:`SimplexOptions`.

        Returns
        -------
        None
            The method validates and initializes this SimplexOptions instance in place. It returns
            no value.

        Raises
        ------
        TypeError
            If the pivot budget is not an integer or the pivot rule is not a string.
        ValueError
            If the pivot budget, certificate tolerance, or pivot rule is invalid.
        """
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.tolerance <= 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and positive.")
        if not isinstance(self.pivot_rule, str):
            raise TypeError("pivot_rule must be 'dantzig' or 'bland'.")
        if self.pivot_rule not in ("dantzig", "bland"):
            raise ValueError("pivot_rule must be 'dantzig' or 'bland'.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SimplexIteration(IterationRecord):
    """Record one completed Gauss--Jordan simplex pivot.

    The record stores the transformed tableau and basis after the pivot, with zero-based (first
    index is 0) entering and leaving indices. The public point and objective use original design
    coordinates. tableau_objective belongs to the transformed feasibility or optimization phase.
    This distinction preserves the meaning of the auxiliary Phase I objective. With free coordinates
    (lower bound -inf), the tableau, basis, and indices belong to the split problem of the module
    Free coordinates section, while the point uses the caller's coordinates.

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

    The record copies the transformed design, objective, entering column, and leaving row.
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

    The record holds the final tableau, explicit basis, status, and diagnostic message together.
    The outer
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

    The function normalizes affine (linear terms plus a constant) coefficients and optional
    constraints before the two-phase solve. Empty lower bounds mean zero; empty upper bounds mean
    positive infinity. A lower bound of -inf makes its coordinate free: the solver splits it into
    two nonnegative parts (see the module Free coordinates section). The function uses the
    supplied SimplexOptions or its defaults. It returns original-coordinate designs and
    objectives with separate phase and termination evidence. Artificial variables construct
    feasibility before optimization of the original objective. Every completed Gauss--Jordan pivot
    is retained as a SimplexIteration.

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
        Per-variable lower bounds: finite values or -inf. None or an empty array means zero.
    upper : array_like or None
        Per-variable upper bounds: finite values or +inf. None or an empty array means positive
        infinity.
    options : SimplexOptions | None
        One shared pivot budget across phase I, artificial-basis cleanup and
        phase II, the relative scaled-tableau optimality/feasibility tolerance, and the pivot
        rule.

    Returns
    -------
    LinearProgrammingResult
        Returned design/objective, slack values, phase summaries, termination
        data, and the complete Python pivot history. ``slack_values`` uses the layout of
        :func:`solve_linear_program`: ``b - A @ x`` for each inequality row, then ``x - lower``
        and ``upper - x`` for each variable. An infinite bound gives an infinite entry.
        ``phase_one_status`` is None when no artificial variables are needed, and
        ``phase_two_status`` is None when Phase I or the artificial-basis cleanup does not end
        at a feasible basis. With free coordinates, every point is mapped back to the caller's
        coordinates, while each pivot tableau and basis belongs to the split problem.
        ``feasible`` is the final primal feasibility check of the candidate whenever Phase II ran
        (also at ``MAX_ITERATIONS``, ``UNBOUNDED``, and a failed certificate), and None when
        Phase I or the artificial-basis cleanup stopped first.

    Raises
    ------
    ValueError
        The coefficients or bounds are invalid, or coordinate scaling leaves the float64 range.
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
    free = ~np.isfinite(lower_values)
    if np.any(free):
        return _solve_split_problem(
            coefficients,
            float(constant),
            inequalities,
            inequality_values,
            equalities,
            equality_values,
            bounds,
            free,
            simplex_options,
        )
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
    """Return one lower bound per objective coordinate: a finite value or -inf.

    If value is None or empty, the function returns zeros of length dimension. Otherwise, it
    flattens its real values and rejects an incorrect length, NaN, or positive infinity. A finite
    lower-bound shift defines a nonnegative simplex decision coordinate; a -inf bound marks a free
    coordinate, which the solver splits into two nonnegative parts.

    Parameters
    ----------
    value : ArrayLike | None
        Lower bounds, or None or an empty array for zero lower bounds.
    dimension : int
        Number of design variables.

    Returns
    -------
    FloatArray
        Lower bounds, shape (dimension,); finite values or negative infinity.

    Raises
    ------
    ValueError
        The bounds have another length or hold NaN or positive infinity.
    """

    if value is None or np.asarray(value).size == 0:
        return np.zeros(dimension, dtype=np.float64)
    lower = as_float_array(value, name="bound").reshape(-1)
    if lower.size != dimension or np.any(np.isnan(lower)) or np.any(np.isposinf(lower)):
        raise ValueError(
            "simplex lower bounds must match the objective dimension and be finite or -inf."
        )
    return lower


def _simplex_upper_bound(value: ArrayLike | None, dimension: int) -> FloatArray:
    """Return one upper bound per objective coordinate.

    If value is None or empty, the function returns positive infinity for each coordinate.
    Otherwise, it flattens its real values and rejects an incorrect length, NaN, or negative
    infinity. Infinite upper bounds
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


def _solve_split_problem(
    linear: FloatArray,
    constant: float,
    inequality_matrix: FloatArray,
    inequality_rhs: FloatArray,
    equality_matrix: FloatArray,
    equality_rhs: FloatArray,
    bounds: Bounds,
    free: BoolArray,
    options: SimplexOptions,
) -> LinearProgrammingResult:
    """Solve a linear program after splitting each free coordinate into two nonnegative parts.

    The function writes each coordinate with lower bound -inf as x = x_plus - x_minus, with
    x_plus >= 0 and x_minus >= 0. It turns its finite upper bound u into the row
    x_plus - x_minus <= u. It solves this split problem with the dense two-phase simplex. Then it
    maps the candidate, the initial point, and every pivot point back with
    ``x = split_map @ z``. The initial point is the split tableau origin, clipped to the supplied
    bounds. The function reports slack in the caller layout; a free coordinate has the slack
    entry ``x - lower = +inf``.

    The split keeps the feasible set and the objective values: every split point maps to one
    supplied point, and every supplied point has split points. The two columns of one free
    coordinate are exact negatives, and Gauss--Jordan row operations keep them exact negatives.
    Both columns therefore cannot be basic together, one part of each pair is zero, and the map
    back is exact. The feasibility and dual checks of the split solve thus also qualify the mapped
    candidate.

    Parameters
    ----------
    linear : FloatArray
        Objective coefficients, shape (n_variables,).
    constant : float
        Objective constant.
    inequality_matrix, inequality_rhs : FloatArray
        Supplied inequality rows, shape (n_inequalities, n_variables), and right-hand sides.
    equality_matrix, equality_rhs : FloatArray
        Supplied equality rows, shape (n_equalities, n_variables), and right-hand sides.
    bounds : Bounds
        Supplied bounds; a lower bound of -inf marks a free coordinate.
    free : BoolArray
        Mask of the free coordinates, shape (n_variables,), with at least one True entry.
    options : SimplexOptions
        Shared pivot budget, tolerance, and pivot rule.

    Returns
    -------
    LinearProgrammingResult
        Result in caller coordinates. Its problem is the supplied problem. Each pivot record keeps
        the split tableau and basis, in which the x_minus columns follow the design columns.
    """
    dimension = linear.size
    identity = np.eye(dimension)
    # x = split_map @ z, where z holds every design part and then one x_minus part per free column.
    split_map = np.hstack((identity, -identity[:, free]))
    free_count = int(np.count_nonzero(free))
    bounded_free = free & np.isfinite(bounds.upper)
    split_bounds = Bounds(
        np.concatenate((np.where(free, 0.0, bounds.lower), np.zeros(free_count))),
        np.concatenate((np.where(free, np.inf, bounds.upper), np.full(free_count, np.inf))),
    )
    split = _dense_two_phase_simplex(
        linear @ split_map,
        constant,
        np.vstack((inequality_matrix @ split_map, identity[bounded_free] @ split_map)),
        np.concatenate((inequality_rhs, bounds.upper[bounded_free])),
        equality_matrix @ split_map,
        equality_rhs,
        split_bounds,
        options,
    )
    candidate = split_map @ split.point
    # The split tableau origin maps to x = 0 for a free coordinate, which can lie above a
    # negative upper bound. Clip it, so the reported start lies inside the supplied bounds.
    initial = bounds.clip(split_map @ split.initial_point)[0]
    history = tuple(
        replace(
            record,
            point=split_map @ record.point,
            objective_value=float(linear @ (split_map @ record.point) + constant),
        )
        for record in split.history
    )
    program = LinearProgram(
        linear=linear,
        constant=constant,
        bounds=bounds,
        inequality_matrix=inequality_matrix,
        inequality_rhs=inequality_rhs,
        equality_matrix=equality_matrix,
        equality_rhs=equality_rhs,
    )
    return replace(
        split,
        problem=typed_program_to_problem(
            program,
            name="dense_two_phase_simplex",
            initial_design=initial,
            tolerance=options.tolerance,
        ),
        point=candidate,
        objective_value=float(linear @ candidate + constant),
        initial_point=initial,
        initial_objective_value=float(linear @ initial + constant),
        history=history,
        slack_values=np.concatenate(
            (
                inequality_rhs - inequality_matrix @ candidate,
                candidate - bounds.lower,
                bounds.upper - candidate,
            )
        ),
    )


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

    The function scales each coordinate by its bound width (:func:`_simplex_coordinate_scale`),
    shifts it by its scaled lower bound, scales the rows, adds slack/artificial variables, and
    constructs an explicit constraint-row basis. Scaling before the shift keeps finite bounds with
    an overflowing width finite in the tableau. The function shares the pivot budget across
    Phase I, cleanup, and Phase II. It returns every completed pivot and phase status, including
    failure or an exhausted budget. Independent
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
        ``feasible`` holds the primal check after every Phase II end, else None.

    Raises
    ------
    ValueError
        Coordinate scaling of the rows or the objective leaves the float64 range.
    """

    dimension = linear.size
    finite_upper = np.isfinite(bounds.upper)
    # Original-unit rows for the final feasibility check; finite upper bounds become rows.
    inequalities = np.vstack((inequality_matrix, np.eye(dimension)[finite_upper]))
    rhs = np.concatenate((inequality_rhs, bounds.upper[finite_upper]))
    # 1. Scale each decision column by its bound width. Scale
    # before the lower-bound shift, so finite bounds whose width overflows stay finite.
    coordinate_scale = _simplex_coordinate_scale(bounds)
    scaled_lower = bounds.lower / coordinate_scale
    scaled_upper = bounds.upper / coordinate_scale
    transformed_inequalities = np.vstack(
        (inequality_matrix * coordinate_scale, np.eye(dimension)[finite_upper])
    )
    transformed_equalities = equality_matrix * coordinate_scale
    if not np.all(np.isfinite(transformed_inequalities)) or not np.all(
        np.isfinite(transformed_equalities)
    ):
        raise ValueError("simplex coordinate scaling exceeds finite precision.")
    # 2. Shift by the scaled lower bound, so z = x / s - lower / s >= 0.
    shifted_rhs = (
        np.concatenate((inequality_rhs, scaled_upper[finite_upper]))
        - transformed_inequalities @ scaled_lower
    )
    shifted_equalities = equality_rhs - transformed_equalities @ scaled_lower
    inequality_count = transformed_inequalities.shape[0]
    equality_count = equality_matrix.shape[0]
    # Row-implied movement limits of z. Only the dual certificate uses them.
    coordinate_limits = _simplex_coordinate_limits(
        transformed_inequalities,
        shifted_rhs,
        transformed_equalities,
        shifted_equalities,
        scaled_upper - scaled_lower,
    )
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
        # The Phase I objective sums artificial variables in row-scaled units.
        phase_one = _solve_tableau(tableau, basis, options, objective_unit=1.0)
        tableau, basis = phase_one.tableau, phase_one.basis
        history.extend(
            _simplex_iterations(
                phase_one.pivots,
                phase=1,
                start_iteration=0,
                scaled_lower=scaled_lower,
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
                            scaled_lower=scaled_lower,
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
    # One caller objective unit in Phase II tableau units; Phase II divides costs by their scale.
    objective_unit = 1.0
    if status is OptimizationStatus.OPTIMAL:
        cost = np.zeros(tableau.shape[1] - 1)
        transformed_linear = linear * coordinate_scale
        if not np.all(np.isfinite(transformed_linear)):
            raise ValueError("simplex objective scaling exceeds finite precision.")
        objective_scale = float(np.max(np.abs(transformed_linear))) or 1.0
        objective_unit = 1.0 / objective_scale
        cost[:dimension] = transformed_linear / objective_scale
        tableau = _canonical_tableau(tableau, cost, basis)
        phase_two_controls = replace(options, max_iterations=options.max_iterations - len(history))
        phase_two = _solve_tableau(tableau, basis, phase_two_controls, objective_unit)
        tableau, basis = phase_two.tableau, phase_two.basis
        history.extend(
            _simplex_iterations(
                phase_two.pivots,
                phase=2,
                start_iteration=len(history),
                scaled_lower=scaled_lower,
                coordinate_scale=coordinate_scale,
                linear=linear,
                constant=constant,
            )
        )
        phase_two_status = phase_two.status
        status, message = phase_two.status, phase_two.message
    values = _tableau_values(tableau, basis)
    # Undo the shift, then the scale: x = (z + lower / s) * s stays finite for every finite bound.
    candidate = (values[:dimension] + scaled_lower) * coordinate_scale
    # Every Phase II end reports its primal check in ``feasible``; a stop in Phase I or the
    # artificial-basis cleanup leaves it unavailable (None).
    feasible: bool | None = None
    if phase_two_status is not None:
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
        feasible = failure is None
        if status is OptimizationStatus.OPTIMAL:
            reduced = tableau[-1, :-1]
            # Check primal feasibility and dual feasibility before declaring an optimum.
            # No nonbasic column may keep a material improving reduced cost, and the
            # canonical objective row must have zero reduced costs for basis variables.
            if failure is None and (
                _improving_columns(tableau, basis, options.tolerance, objective_unit).size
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
                    coordinate_limits,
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
    # A bound gap beyond the float64 range, such as upper - x on [-1e308, 1e308], rounds to +inf.
    with np.errstate(over="ignore"):
        slack_values = np.concatenate(
            (
                inequality_rhs - inequality_matrix @ candidate,
                candidate - bounds.lower,
                bounds.upper - candidate,
            )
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
        feasible=feasible,
        # Report slack in the shared caller layout: inequality rows, then x - lower and
        # upper - x for every variable. The tableau rows for finite upper bounds are internal.
        slack_values=slack_values,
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

    For a nonnegative row and nonnegative right-hand side, the function uses each positive
    coefficient's implied coordinate limit.
    It flips nonpositive equality rows before this check.
    It rounds an implied limit upward to avoid excluding a feasible boundary through
    rounding. Only the dual certificate uses these limits; they do not scale the coordinates.

    For a row ``a @ y <= b`` with ``a >= 0``, ``b >= 0``, and ``y >= 0``, each coordinate with
    ``a_i > 0`` satisfies ``y_i <= b / a_i``.

    Parameters
    ----------
    inequalities, inequality_rhs : FloatArray
        Inequality rows and right-hand sides in the transformed tableau coordinates
        ``z = x / scale - lower / scale``.
    equalities, equality_rhs : FloatArray
        Equality rows and right-hand sides in the same coordinates.
    widths : FloatArray
        Transformed bound widths ``upper / scale - lower / scale``, shape (n_variables,);
        infinite for no upper bound.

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


def _simplex_coordinate_scale(bounds: Bounds) -> FloatArray:
    """Return one positive decision-coordinate scale per variable from its bound width.

    The rule is "a coordinate unit is its bound width":

    - ``s_j = upper_j - lower_j`` when that width is finite and positive;
    - ``s_j = max(|lower_j|, |upper_j|)`` when both bounds are finite but their width overflows
      the float64 range (for example [-1e308, 1e308]);
    - ``s_j = 1`` otherwise: an infinite upper bound, a fixed coordinate (zero width), or a
      split part of a free coordinate.

    The tableau then works in ``z = x / s - lower / s``, so a bounded coordinate moves over
    [0, 1] (or [0, 2] after an overflowing width). Equal unit ranges make the Dantzig rule
    compare objective changes per full range instead of per caller unit. A small slope on a
    coordinate without a finite width stays material through the attainable-gain rule of
    :func:`_improving_columns`. The product ``cost * maximum_step`` does not change under column
    scaling, so such a slope is material under any column scale. The scale of an unbounded column
    mainly changes the pivot order and the relative reduced-cost threshold.

    Parameters
    ----------
    bounds : Bounds
        Finite lower bounds and finite or infinite upper bounds, shape (n_variables,).

    Returns
    -------
    FloatArray
        Positive finite scale per coordinate, shape (n_variables,).
    """
    lower, upper = bounds.lower, bounds.upper
    with np.errstate(over="ignore", invalid="ignore"):
        width = upper - lower
    scale = np.ones(lower.size)
    scalable = np.isfinite(width) & (width > 0.0)
    scale[scalable] = width[scalable]
    overflow = np.isfinite(lower) & np.isfinite(upper) & ~np.isfinite(width)
    scale[overflow] = np.maximum(np.abs(lower[overflow]), np.abs(upper[overflow]))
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

    The function recovers dual multipliers from the explicit basis and refines their linear
    residuals. It corrects inequality multiplier signs and bounds residual gains using finite
    coordinate limits. It rejects NaN or infinite evidence or an unresolved gain on an unbounded
    coordinate. It compares the primal and dual objectives with the configured relative
    tolerance.

    The primal objective is the candidate value.
    The dual objective is a lower bound derived from constraint multipliers.
    Their difference measures the remaining possible improvement.
    The gap passes when it is finite and ``abs(gap)`` is at most ``tolerance * max(1,
    abs(primal), abs(dual))``.

    A negative residual cost on an unbounded coordinate makes the dual bound minus infinity. A
    residual cost within its own dot-product roundoff, ``8 * (n_rows + 1) * eps * (|cost_j| +
    |A_j| @ |dual|)``, cannot be told apart from zero, so it counts as zero. Without this
    allowance, a basic or free coordinate, whose exact residual cost is zero, would fail at random.
    Here eps is the float64 machine epsilon and ``A_j`` is the column of coordinate j.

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
    roundoff = (
        8.0
        * (rhs.size + 1)
        * np.finfo(np.float64).eps
        * (np.abs(cost[:dimension]) + np.abs(coefficients[:, :dimension]).T @ np.abs(dual))
    )
    negative = residual_cost < 0.0
    unbounded = ~np.isfinite(limits)
    if np.any(negative & unbounded & (residual_cost < -roundoff)):
        return "An unbounded coordinate prevents a verified simplex dual lower bound."
    bounded_negative = negative & ~unbounded
    dual_value = float(rhs @ dual + residual_cost[bounded_negative] @ limits[bounded_negative])
    primal_value = float(cost[:dimension] @ point)
    gap = primal_value - dual_value
    scale = max(1.0, abs(primal_value), abs(dual_value))
    if not np.isfinite(gap) or abs(gap) > tolerance * scale:
        return "The simplex primal/dual objective gap exceeds tolerance."
    return None


def _canonical_tableau(rows: FloatArray, cost: FloatArray, basis: IntArray) -> FloatArray:
    """Append the reduced-cost objective row for the supplied explicit basis.

    The function starts with negative minimization costs and eliminates basic-column costs with
    constraint rows.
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

    The function requires the selected pivot to be finite and nonzero without an absolute
    magnitude cutoff. It normalizes the pivot row and eliminates the pivot column from all other
    rows. It rejects NaN or infinite results because they cannot represent a reliable equivalent
    constraint system.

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

    The function initializes nonbasic values to zero and assigns each basic column its
    constraint-row value.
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

    The function retains the full tableau and basis with the first dimension transformed design
    coordinates. It records entering/leaving indices and the transformed tableau objective for
    later public conversion.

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


def _improving_columns(
    tableau: FloatArray, basis: IntArray, tolerance: float, objective_unit: float
) -> IntArray:
    """Return the nonbasic columns whose positive reduced cost is a material improvement.

    A positive reduced cost is material when it exceeds ``tolerance`` times the largest reduced-cost
    magnitude of the row. A smaller positive cost is material when the largest step that the ratio
    test allows changes the objective by more than ``tolerance * max(objective_unit,
    |objective|)``. A positive cost on a column that no row blocks is always material.

    The relative threshold ignores rounding-level reduced costs, which would only make pivots on
    noise. The attainable-gain test keeps a small slope over a wide variable range, because its
    total objective change can still be large. An unblocked direction has unlimited gain. The
    gain floor is one objective unit. Phase II divides its costs by their largest magnitude, so one
    caller objective unit is ``1 / objective_scale`` in tableau units. The tableau objective
    excludes the additive constant, which therefore cannot change a pivot decision.

    Parameters
    ----------
    tableau : FloatArray
        Canonical tableau with the reduced-cost row last and the right-hand side as the last
        column. Positive reduced costs mark improving directions.
    basis : IntArray
        Basic column of each constraint row.
    tolerance : float
        Positive relative tolerance.
    objective_unit : float
        Positive tableau value of one objective unit: 1 in Phase I and ``1 / objective_scale``
        in Phase II.

    Returns
    -------
    IntArray
        Material improving nonbasic column indices in ascending order; empty at a materially
        optimal tableau.
    """
    costs = tableau[-1, :-1]
    nonbasic = np.ones(costs.size, dtype=bool)
    nonbasic[basis] = False
    threshold = tolerance * float(np.max(np.abs(costs))) if costs.size else 0.0
    gain_tolerance = tolerance * max(objective_unit, abs(float(tableau[-1, -1])))
    improving = nonbasic & (costs > threshold)
    rhs = tableau[: basis.size, -1]
    for column in np.flatnonzero(nonbasic & (costs > 0.0) & ~improving):
        coefficient = tableau[: basis.size, column]
        positive = coefficient > 0.0
        maximum_step = (
            float(np.min(np.maximum(rhs[positive], 0.0) / coefficient[positive]))
            if np.any(positive)
            else np.inf
        )
        improving[column] = (
            not np.isfinite(maximum_step) or costs[column] * maximum_step > gain_tolerance
        )
    return np.flatnonzero(improving)


def _solve_tableau(
    tableau: FloatArray, basis: IntArray, options: SimplexOptions, objective_unit: float
) -> _TableauSolve:
    """Pivot one simplex phase until optimality, unboundedness, numerical failure, or its budget.

    The function enters one material improving nonbasic column (see
    :func:`_improving_columns`) chosen by the pivot rule. The Dantzig rule takes the largest
    reduced cost; the Bland rule takes the lowest column index. The ratio test uses positive
    entering-column coefficients. It treats ratios within ``tolerance * |minimum ratio|`` of the
    minimum as ties. The Dantzig rule takes the lowest tied row; the Bland rule takes the row
    whose basic variable has the lowest index. The function returns the endpoint, explicit
    basis, and all completed pivots. Bland's two index rules prevent repeated
    bases (cycling) in degenerate exact-arithmetic problems; the Dantzig rule does not.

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
        Pivot budget of this phase, the relative materiality and ratio-tie tolerance, and the
        pivot rule.
    objective_unit : float
        Tableau value of one objective unit for the materiality gain floor; see
        :func:`_improving_columns`.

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
        improving = _improving_columns(current, current_basis, options.tolerance, objective_unit)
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
        if options.pivot_rule == "bland":
            entering = int(improving[0])
        else:
            entering = int(improving[np.argmax(current[-1, improving])])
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
        if options.pivot_rule == "bland":
            leaving = int(ties[np.argmin(current_basis[ties])])
        else:
            leaving = int(ties[0])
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
    scaled_lower: FloatArray,
    coordinate_scale: FloatArray,
    linear: FloatArray,
    constant: float,
) -> list[SimplexIteration]:
    """Map completed internal pivots to public simplex iteration records.

    The function applies ``(design + scaled_lower) * coordinate_scale`` to each transformed
    design. It evaluates its original linear objective, and retains the phase tableau and pivot
    indices. It offsets iteration numbers by the pivots completed in earlier phases.

    Parameters
    ----------
    pivots : tuple[_TableauPivot, ...]
        Completed pivots of one phase, in order.
    phase : int
        Phase number, 1 or 2.
    start_iteration : int
        Number of pivots completed before this phase.
    scaled_lower, coordinate_scale : FloatArray
        Scaled lower bounds ``lower / coordinate_scale`` and the positive coordinate scales,
        shape (n_variables,).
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
            point=(pivot.design[: linear.size] + scaled_lower) * coordinate_scale,
            objective_value=float(
                linear @ ((pivot.design[: linear.size] + scaled_lower) * coordinate_scale)
                + constant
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

    The function requires a finite candidate and checks its bounds and affine (linear terms plus
    a constant) constraint residuals. It scales each allowance by its arithmetic terms and by the
    coordinate scales. These checks account for rounding while preserving the caller's physical
    coordinates.

    A bound allowance is ``tolerance * (scale + abs(bound) + abs(x))``. A row allowance is
    ``tolerance * (abs(rhs) + abs(A) @ (abs(x) + scale))``. The tableau works in the coordinates ``x
    / scale``, so its rounding error in ``x`` is proportional to ``scale``; the scale term accepts
    that error in physical units. A finite upper bound, which is also an inequality row ``x <= u``,
    then gets the same allowance in both checks. The formulas are plain: near the float64 range
    limit, for example on [-1e308, 1e308], a sum of terms can round to +inf. An infinite allowance
    accepts its check.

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
        allowances. The solver reports ``feasible = message is None`` after Phase II.
    """

    if not np.all(np.isfinite(candidate)):
        return "The final simplex candidate contains nonfinite values."
    with np.errstate(over="ignore"):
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
            scale = tolerance * (
                np.abs(inequality_rhs)
                + np.abs(inequality_matrix) @ (np.abs(candidate) + coordinate_scale)
            )
            if np.any(residual > scale):
                return "The final simplex candidate violates an inequality constraint."
        if equality_matrix.size:
            residual = np.abs(equality_matrix @ candidate - equality_rhs)
            scale = tolerance * (
                np.abs(equality_rhs)
                + np.abs(equality_matrix) @ (np.abs(candidate) + coordinate_scale)
            )
            if np.any(residual > scale):
                return "The final simplex candidate violates an equality constraint."
    return None
