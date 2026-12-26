# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Dense primal and dual simplex methods for linear programs.

A linear program (LP) minimizes ``c @ x + constant`` subject to ``A @ x <= b``, ``E @ x == d``,
and ``lower <= x <= upper``. The simplex method stores it as a tableau: a coefficient table of the
constraint rows and the objective row. A basis selects one variable per row, whose value the row
then determines once the other (nonbasic) variables are set. A pivot is one Gauss--Jordan
elimination step. It exchanges one basic variable for a nonbasic one and keeps the rows
equivalent. This solver keeps dense tableaus, so it suits teaching and small or badly scaled
programs that need a certified status. For large programs, use :func:`solve_linear_program`.

Cold starts
-----------
1. Each coordinate is divided by its bound width (:func:`_simplex_coordinate_scale`) and then
   shifted by its scaled lower bound, so that the tableau variables ``z = x / s - lower / s`` are
   nonnegative. Each bounded coordinate then moves over a unit range, so the pivot rule compares
   objective changes per full range instead of per caller unit. Scaling before the shift keeps a
   finite bound with an overflowing width finite. A finite upper bound becomes a row.
2. Each row is divided by its largest coefficient magnitude, so ``1e-12 * x <= 1`` and
   ``x <= 1e12`` give the same row.
3. Each inequality gets a slack variable: its unused allowance. A row with a negative right-hand
   side is negated, and its slack becomes a surplus variable, the excess over the reversed
   inequality. Each equality and each negated row gets an artificial variable, which gives a
   starting basis.
4. Phase I minimizes the sum of the artificial variables to find a feasible basis. A cleanup
   step pivots the remaining artificial variables out of the basis, or deletes a redundant row.
   Phase II minimizes the original objective.

Cold pivot rules
----------------
A reduced cost is the objective change per unit increase of a nonbasic variable. The ratio test
finds the row that first blocks this increase. A pivot enters only a column whose reduced cost is
material: large relative to the largest reduced cost, or large enough that the step that the
ratio test allows changes the objective materially (its attainable gain). The first test ignores
rounding-level reduced costs. The second keeps a small slope over a wide range, whose total
objective change can still be large. A column that no row blocks has unlimited gain.

The Dantzig rule enters the largest material reduced cost and breaks ratio ties by the lowest
row. The Bland rule enters the lowest-index material column and breaks ratio ties by the
lowest-index basic variable. A degenerate pivot changes the basis without moving the design.
Degenerate pivots can repeat a basis without end (cycling) under the Dantzig rule. The Bland rule
prevents cycling in exact arithmetic.

The materiality test judges each column alone, but the dual certificate (Certified statuses)
bounds the sum of all remaining gains. Several immaterial gains can therefore add up past the
certificate tolerance. When Phase II has no material column and the certificate fails, a
certificate pivot enters the column with the largest positive attainable gain, under both rules,
and the phase continues. The phase stops when the certificate passes, when no column has a
positive gain, or when the pivot budget runs out after a failed certificate. In each case the
final certificate check decides the status, also when the pivots exposed a material column.
A tableau whose certificate passes gets no certificate pivot.

Free coordinates
----------------
The tableau needs nonnegative variables. A coordinate with lower bound -inf has no shift, so the
solver writes it as ``x = x_plus - x_minus`` with ``x_plus >= 0`` and ``x_minus >= 0``: the
textbook variable split. A finite upper bound u of a free coordinate becomes the inequality row
``x_plus - x_minus <= u``. The solver solves this split problem and maps every point back with
``x = x_plus - x_minus``. The split keeps the feasible set and every objective value. The two
columns of one coordinate are exact negatives, and row operations keep them so. Both parts cannot
be basic together, so one part of each pair is zero, and the map back is exact. Saved tableaus and
bases belong to the split problem: the x_minus columns follow the design columns, and the
free-coordinate upper rows follow the supplied inequality rows. The final basis and constraint
tableau on the result instead use the supplied coordinates.

Bounded dual simplex
--------------------
A change to a bound or a right-hand side can make the old solution infeasible.
It preserves the reduced costs of the basis. A warm start uses Dantzig's upper-bounding
technique. Nonbasic variables stay at their lower or upper bounds. An upper-bound variable
can only decrease, which reverses its column and reduced cost in the ratio test. A nonbasic
variable without a lower bound can also move down from zero.

The dual simplex starts with nonnegative reduced costs in every available direction.
It selects a basic variable outside its bounds. Dantzig takes the largest violation.
Bland takes the lowest basic column index. A candidate direction must move that
variable toward the violated bound. The dual ratio test minimizes the reduced cost per
unit of repair. This keeps all other directional reduced costs nonnegative. The leaving
variable stays at the violated bound. The entering variable can cross its opposite bound
and leave on a later pivot. If no direction can help, the row proposes a separating
certificate. The same independent checks qualify cold and warm solutions.

Certified statuses
------------------
The tableau accumulates rounding, so the solver checks each claim against the supplied model:

- Optimality: the candidate must pass a primal feasibility check, and a dual certificate must give
  an independent lower bound on every feasible objective that is close to the candidate objective
  (:class:`SimplexDualCertificate`).
- Infeasibility: a positive Phase I objective alone proves nothing. For example, the rows
  ``x1 + x2 = 2^21``, ``x1 + 2 * x2 = 3 * 2^20``, and ``2 * x1 + 3 * x2 = 5 * 2^20`` have the
  solution [2^20, 2^20], but Phase I can end with a positive objective made of cancellation
  noise. The claim needs a separating certificate: multipliers whose combination of the supplied
  rows contradicts every point of the box (:func:`_verified_contradiction`).
- Unboundedness: a column without a blocking row only proposes a ray, because rounding can remove
  a blocking coefficient. The claim needs an origin that is feasible within rounding and an
  improving recession direction whose row slopes have exact signs
  (:func:`_unbounded_claim_failure`). A ray in Phase I is always rounding, because the sum of the
  artificial variables cannot decrease without limit.

Limits: both certificates need exact cancellation. Rounded multipliers of general real rows rarely
cancel exactly on a free coordinate, and a computed direction rarely has an exact zero slope on a
binding row. A truly infeasible or unbounded problem of this kind can therefore fail its check.
The origin of a ray is checked only within rounding, so equality rows that are inconsistent only
at a rounding level can still pass the unboundedness check.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import simplex
>>> result = simplex([-1.0], 0.0, None, None, None, None, [0.0], [2.0])
>>> np.allclose(result.point, [2.0], atol=1e-10)
True
>>> bool(np.isclose(result.objective_value, -2.0, atol=1e-10))
True
>>> final_pivot = result.history[-1]
>>> child = simplex([-1.0], 0.0, None, None, None, None, [0.0], [1.0], warm_start=result.basis)
>>> child.success and child.n_iterations == 0
True
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
)
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point.problem import (
    Bounds,
    _as_real_scalar,
    _constraint_matrix,
    _constraint_rhs,
    _normalize_real_fields,
)
from designoptpy.point.program_models import (
    LinearProgram,
    _require_continuous_program,
    typed_program_to_problem,
)
from designoptpy.point.results import (
    EvaluationCounts,
    InfeasibilityCandidate,
    InfeasibilityCertificate,
    IterationRecord,
    LinearProgrammingResult,
    OptimizationStatus,
    SimplexBasis,
    SimplexDualCertificate,
)


@dataclass(frozen=True, slots=True, eq=False)
class SimplexOptions(ImmutableArrayRecord):
    """Options of :func:`simplex`.

    The module docstring explains the pivot rules and the certified statuses.

    Attributes
    ----------
    max_iterations : int, default=100
        Largest number of pivots, at least 0. Phase I, the cleanup, and Phase II share it.
    tolerance : float, default=1e-10
        Relative tolerance, finite and positive, in the scaled tableau. It sets the materiality
        threshold of a reduced cost (:func:`_improving_columns`), the allowance of a ratio tie,
        and the accuracy of the primal feasibility check and of the dual certificate.
    pivot_rule : {'dantzig', 'bland'}, default="dantzig"
        Entering and leaving rule (module, Cold pivot rules and Bounded dual simplex).
        Tradeoff: the Dantzig rule usually
        needs fewer pivots, but it can cycle on a degenerate problem. The Bland rule cannot
        cycle in exact arithmetic, but it can need more pivots. Rounding limits both guarantees.
    retain_tableau : bool, default=True
        True keeps each pivot tableau and the final constraint tableau.
        Tradeoff: one tableau holds about ``rows * columns`` numbers.
    history_limit : int | None, default=None
        Keep only this many of the newest pivot records, at least 0, with their absolute
        iteration numbers. Zero keeps no record, and the solver then builds none. None keeps
        all.

    Neither retention control changes the pivots, ``n_iterations``, or the statuses.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain.
    """

    max_iterations: int = 100
    tolerance: float = 1e-10
    pivot_rule: Literal["dantzig", "bland"] = "dantzig"
    retain_tableau: bool = True
    history_limit: int | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.tolerance <= 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and positive.")
        if not isinstance(self.pivot_rule, str):
            raise TypeError("pivot_rule must be 'dantzig' or 'bland'.")
        object.__setattr__(
            self,
            "pivot_rule",
            parse_choice(self.pivot_rule, ("dantzig", "bland"), name="pivot_rule"),
        )
        if not isinstance(self.retain_tableau, bool):
            raise TypeError("retain_tableau must be a boolean.")
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SimplexIteration(IterationRecord):
    """One completed pivot.

    ``point`` and ``objective_value`` use the caller's coordinates and objective. The other fields
    describe the scaled tableau for cold starts, including the split of free coordinates.
    Dual pivots use the supplied coordinates and :class:`SimplexBasis` column order.
    Indices start at 0.

    Attributes
    ----------
    tableau : FloatArray | None
        Tableau after the pivot: the constraint rows, then the objective row; the right-hand
        side is the last column. A Phase I tableau also holds the artificial columns. None when
        ``SimplexOptions.retain_tableau`` is False.
    phase : int
        1 for Phase I and the cleanup, 2 for Phase II.
    entering_variable : int
        Tableau column that entered the basis.
    leaving_row : int
        Constraint row that the ratio test selected.
    basis : IntArray
        Basic column of each constraint row after the pivot.
    tableau_objective : float
        Objective of the current phase in tableau units: the sum of the artificial variables in
        Phase I, and the scaled cost of the tableau variables z in Phase II, without the
        constant and the lower-bound shift. Dual pivots use the supplied cost without the constant.
    at_upper : BoolArray | None
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Upper bound choices as in :class:`SimplexBasis` after a dual pivot. None for cold starts.
    """

    tableau: FloatArray | None
    phase: int
    entering_variable: int
    leaving_row: int
    basis: IntArray
    tableau_objective: float
    at_upper: BoolArray | None = None


@dataclass(frozen=True, slots=True)
class _CallerModel:
    """Supplied model that decides an infeasibility or unboundedness claim.

    A claim must hold on the supplied coordinates, so a split solve keeps this record.

    Attributes
    ----------
    linear : FloatArray
        Supplied objective coefficients, shape (n_variables,).
    inequality_matrix, inequality_rhs : FloatArray
        Supplied inequality rows, shape (n_inequalities, n_variables), and right-hand sides.
    equality_matrix, equality_rhs : FloatArray
        Supplied equality rows, shape (n_equalities, n_variables), and right-hand sides.
    bounds : Bounds
        Supplied bounds; a lower bound of -inf marks a free coordinate.
    split_map : FloatArray
        Map ``x = split_map @ z`` from tableau design columns to supplied coordinates.
    """

    linear: FloatArray
    inequality_matrix: FloatArray
    inequality_rhs: FloatArray
    equality_matrix: FloatArray
    equality_rhs: FloatArray
    bounds: Bounds
    split_map: FloatArray


@dataclass(frozen=True, slots=True)
class _TableauPivot:
    """Internal snapshot of one pivot, in tableau coordinates.

    ``count`` is the number of pivots of its phase up to and including this pivot, so a capped
    history keeps the absolute iteration numbers. ``tableau`` is None when it is not retained.
    """

    tableau: FloatArray | None
    design: FloatArray
    tableau_objective: float
    entering_variable: int
    leaving_row: int
    basis: IntArray
    count: int


@dataclass(frozen=True, slots=True)
class _TableauSolve:
    """End state of one simplex phase.

    ``pivot_count`` counts every pivot, for the shared budget. ``pivots`` holds the snapshots that
    ``SimplexOptions.history_limit`` keeps. ``ray`` is the proposed tableau direction of an
    UNBOUNDED end, one entry per tableau column, and None otherwise.
    """

    tableau: FloatArray
    pivots: tuple[_TableauPivot, ...]
    pivot_count: int
    status: OptimizationStatus
    message: str
    basis: IntArray
    ray: FloatArray | None = None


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
    warm_start: SimplexBasis | None = None,
    integer_variables: ArrayLike | None = None,
) -> LinearProgrammingResult:
    """Solve a linear program with the dense simplex method.

    The module docstring explains the method, the certificates, and their limits.

    Parameters
    ----------
    linear : array_like
        Objective coefficients c, one finite value per design variable, at least one.
    constant : float
        Finite objective constant. It is part of ``objective_value`` and never changes a pivot.
    inequality_matrix, inequality_rhs : array_like or None
        Rows A and right-hand sides b of ``A @ x <= b``. None means no row.
    equality_matrix, equality_rhs : array_like or None
        Rows E and right-hand sides d of ``E @ x == d``. None means no row.
    lower : array_like or None
        Lower bounds, finite or -inf. -inf makes the coordinate free (module, Free coordinates).
        None or an empty array means zero.
    upper : array_like or None
        Upper bounds, finite or +inf. None or an empty array means +inf.
    options : SimplexOptions | None
        None uses ``SimplexOptions()``.
    warm_start : SimplexBasis | None
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        A previous result's basis for bounded dual simplex. Bounds and right-hand
        sides can change. New inequalities can follow the existing ones.
        The solver starts cold if the initial basis is absent, singular or dual infeasible,
        or if the first pivot is unreliable.
    integer_variables : array_like or None
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Must be empty or None. The solver accepts only continuous programs.

    Returns
    -------
    LinearProgrammingResult
        The candidate in caller coordinates, with the pivot records that the options keep. The
        result type defines each field. Specific to this solver:

        - OPTIMAL requires the primal check and a passed dual certificate. A failed check gives
          NUMERICAL_ERROR.
        - INFEASIBLE requires a verified separating certificate, and UNBOUNDED a verified ray. A
          positive Phase I objective without a certificate, a ray that fails its check, a Phase I
          ray, a failed cleanup, and a failed pivot give NUMERICAL_ERROR.
        - ``feasible`` is the primal check of the candidate whenever Phase II ran, whatever the
          status, and None when Phase I or the cleanup stopped first.
        - ``initial_point`` is the lower-bound corner, with 0 (clipped to the upper bound) for a
          free coordinate. A warm start reports its initial basic design clipped to the bounds.
          ``counts.subproblems`` is 2 when Phase I is needed, else 1.

    Raises
    ------
    TypeError, ValueError
        A coefficient, the constant, or a bound is outside its domain, a shape does not agree,
        the coordinate scaling leaves the float64 range, the basis dimensions are incompatible,
        or a variable is declared integer.
    """

    _require_continuous_program(integer_variables, "simplex")
    if warm_start is not None and not isinstance(warm_start, SimplexBasis):
        raise TypeError("warm_start must be a SimplexBasis or None.")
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
            warm_start,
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
        warm_start=warm_start,
    )


def _simplex_lower_bound(value: ArrayLike | None, dimension: int) -> FloatArray:
    """Return one lower bound per coordinate: a finite value or -inf (a free coordinate).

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
    """Return one upper bound per coordinate: a finite value or +inf.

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
        raise ValueError(
            "simplex upper bounds must match the objective dimension and contain only finite "
            "values or positive infinity."
        )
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
    warm_start: SimplexBasis | None,
) -> LinearProgrammingResult:
    """Solve a linear program with free coordinates through the split of the module docstring.

    The map back is exact (module, Free coordinates), so the feasibility and dual checks of the
    split solve also qualify the mapped candidate.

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
        Solver options.
    warm_start : SimplexBasis | None
        Basis in the supplied coordinates.

    Returns
    -------
    LinearProgrammingResult
        Result for the supplied problem, as the result type defines it. The pivot records and
        ``dual_certificate`` describe the split tableau.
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
        _CallerModel(
            linear,
            inequality_matrix,
            inequality_rhs,
            equality_matrix,
            equality_rhs,
            bounds,
            split_map,
        ),
        warm_start,
    )
    candidate = split_map @ split.point
    # The split tableau origin maps to x = 0 for a free coordinate, which can lie above a
    # negative upper bound. Clip it, so the reported start lies inside the supplied bounds.
    initial = bounds.clip(split_map @ split.initial_point)[0]
    history = tuple(
        record
        if isinstance(record, SimplexIteration) and record.at_upper is not None
        else replace(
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
    objective_value = float(linear @ candidate + constant)
    # The multipliers and candidates already belong to the supplied rows, and the ray to the
    # supplied coordinates. The dual bound holds for both forms; the gap uses this objective.
    return replace(
        split,
        problem=typed_program_to_problem(
            program,
            name="dense_two_phase_simplex",
            initial_design=initial,
            tolerance=options.tolerance,
        ),
        point=candidate,
        objective_value=objective_value,
        duality_gap=(
            None if split.dual_lower_bound is None else objective_value - split.dual_lower_bound
        ),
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
    caller: _CallerModel | None = None,
    warm_start: SimplexBasis | None = None,
) -> LinearProgrammingResult:
    """Solve a linear program with finite lower bounds by the steps of the module docstring.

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
        Solver options.
    caller : _CallerModel | None
        Supplied problem of a split solve, which decides an infeasibility or unboundedness claim.
        None means that this model is the supplied problem.
    warm_start : SimplexBasis | None
        Basis in the supplied coordinates.

    Returns
    -------
    LinearProgrammingResult
        Result as described by :func:`simplex`, in the coordinates of this model.

    Raises
    ------
    ValueError
        The coordinate scaling of the rows or the objective leaves the float64 range.
    """

    dimension = linear.size
    supplied = (
        _CallerModel(
            linear,
            inequality_matrix,
            inequality_rhs,
            equality_matrix,
            equality_rhs,
            bounds,
            np.eye(dimension),
        )
        if caller is None
        else caller
    )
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
    # 2. Shift by the scaled lower bound, so z = x / s - lower / s >= 0. One compensated sum keeps
    # a small shift product when large products cancel. Sequential addition gives
    # 1 + 1e16 - 1e16 = 0 for an exact sum of 1, so a zero right-hand side would become 1.
    shifted_rhs = np.concatenate(
        (inequality_rhs, scaled_upper[finite_upper])
    ) - _compensated_products(transformed_inequalities, scaled_lower)
    shifted_equalities = equality_rhs - _compensated_products(transformed_equalities, scaled_lower)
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
    # Sign flip and positive scale of each tableau row; they map a row dual to supplied units.
    row_signs = np.concatenate((np.where(violated, -1.0, 1.0), np.where(negative, -1.0, 1.0)))
    row_scales = np.concatenate((inequality_scale, equality_scale))
    tableau = np.column_stack((coefficients, original_rhs))
    history: list[SimplexIteration] = []
    # Completed pivots of all phases; history keeps only the newest records within the limit.
    pivot_count = 0
    phase_one_status = None
    phase_two_status = None
    status = OptimizationStatus.OPTIMAL
    message = "An optimal simplex tableau was reached."
    # Returned evidence; each stays unavailable unless its check runs.
    infeasibility_candidates: tuple[InfeasibilityCandidate, ...] = ()
    infeasibility_certificate: InfeasibilityCertificate | None = None
    dual_certificate: SimplexDualCertificate | None = None
    unbounded_ray: FloatArray | None = None

    redundant_equalities: list[int] = []
    dual = None if warm_start is None else _bounded_dual(supplied, constant, warm_start, options)
    if dual is None and artificial_count:
        cost = np.zeros(variable_count)
        cost[first_artificial:] = 1.0
        tableau = _canonical_tableau(tableau, cost, basis)
        # The Phase I objective sums artificial variables in row-scaled units.
        phase_one = _solve_tableau(tableau, basis, options, objective_unit=1.0)
        tableau, basis = phase_one.tableau, phase_one.basis
        pivot_count = phase_one.pivot_count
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
        if status is OptimizationStatus.UNBOUNDED:
            # The sum of nonnegative artificial variables has the lower limit zero.
            status = phase_one_status = OptimizationStatus.NUMERICAL_ERROR
            message = (
                "Phase I proposed a ray, but the sum of artificial variables cannot decrease "
                "without limit, so this ray comes from rounding."
            )
        if status is OptimizationStatus.OPTIMAL and tableau[-1, -1] > options.tolerance:
            infeasibility_candidates = _phase_one_candidates(
                coefficients,
                original_rhs,
                basis,
                first_artificial,
                inequality_count,
                row_signs,
                row_scales,
                supplied,
                options.tolerance,
            )
            # The candidate loop stops at the first verified candidate, so only the last one
            # can hold a contradiction.
            last = infeasibility_candidates[-1] if infeasibility_candidates else None
            if last is None or last.contradiction is None:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = (
                    "Phase I kept a positive sum of artificial variables, but no separating "
                    "certificate passed against the supplied rows."
                )
            else:
                status = OptimizationStatus.INFEASIBLE
                infeasibility_certificate = InfeasibilityCertificate(
                    inequality_multipliers=last.inequality_multipliers,
                    equality_multipliers=last.equality_multipliers,
                    contradiction=last.contradiction,
                )
                message = (
                    "Phase I could not reduce the sum of artificial variables to zero, and a "
                    "separating certificate passed against the supplied rows "
                    f"(contradiction {last.contradiction:.6g})."
                )
        if status is OptimizationStatus.OPTIMAL:
            # Count cleanup pivots against the shared budget. Record them as Phase I pivots.
            while np.any(basis >= first_artificial):
                row = int(np.flatnonzero(basis >= first_artificial)[0])
                real_columns = np.setdiff1d(np.arange(first_artificial), basis)
                candidates = real_columns[np.abs(tableau[row, real_columns]) > options.tolerance]
                if candidates.size:
                    if pivot_count >= options.max_iterations:
                        status = OptimizationStatus.MAX_ITERATIONS
                        message = "The maximum number of simplex pivots was reached during cleanup."
                        break
                    entering = int(candidates[0])
                    try:
                        tableau = _pivot_tableau(tableau, row, entering)
                    except FloatingPointError as error:
                        status = OptimizationStatus.NUMERICAL_ERROR
                        message = str(error)
                        break
                    basis[row] = entering
                    if options.history_limit != 0:
                        pivot = _pivot_snapshot(
                            tableau, basis, dimension, entering, row, 1, options.retain_tableau
                        )
                        history.extend(
                            _simplex_iterations(
                                (pivot,),
                                phase=1,
                                start_iteration=pivot_count,
                                scaled_lower=scaled_lower,
                                coordinate_scale=coordinate_scale,
                                linear=linear,
                                constant=constant,
                            )
                        )
                        _keep_newest_records(history, options.history_limit)
                    pivot_count += 1
                elif np.all(np.abs(tableau[row, :first_artificial]) <= options.tolerance):
                    # The dropped artificial column identifies the redundant equality.
                    redundant_equalities.append(
                        int(basis[row]) - first_artificial - int(np.count_nonzero(violated))
                    )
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
    objective_scale = 1.0
    if status is OptimizationStatus.OPTIMAL:
        cost = np.zeros(first_artificial)
        transformed_linear = linear * coordinate_scale
        if not np.all(np.isfinite(transformed_linear)):
            raise ValueError("simplex objective scaling exceeds finite precision.")
        objective_scale = float(np.max(np.abs(transformed_linear))) or 1.0
        objective_unit = 1.0 / objective_scale
        cost[:dimension] = transformed_linear / objective_scale
    initial = bounds.lower.copy()
    if dual is not None:
        history = dual.history
        pivot_count = dual.pivot_count
        status = phase_two_status = dual.status
        message = dual.message
        infeasibility_certificate = dual.certificate
        initial = _split_values(supplied.bounds.clip(dual.initial)[0], supplied)
        candidate = _split_values(dual.point, supplied)
        values = candidate / coordinate_scale - scaled_lower
        # Reinsert upper-bound rows so both paths use the same dual certificate.
        basis = _certificate_basis(dual.basis, supplied)
    elif status is OptimizationStatus.OPTIMAL:
        tableau = _canonical_tableau(tableau, cost, basis)
        phase_two_controls = replace(options, max_iterations=options.max_iterations - pivot_count)

        def certificate_fails(current: FloatArray, current_basis: IntArray) -> bool:
            """Return True when the dual certificate of this Phase II basis fails."""
            failure, _ = _simplex_optimality_message(
                original_coefficients,
                original_rhs,
                cost,
                current_basis,
                _tableau_values(current, current_basis)[:dimension],
                coordinate_limits,
                inequality_count,
                options.tolerance,
            )
            return failure is not None

        phase_two = _solve_tableau(
            tableau, basis, phase_two_controls, objective_unit, certificate_fails
        )
        tableau, basis = phase_two.tableau, phase_two.basis
        history.extend(
            _simplex_iterations(
                phase_two.pivots,
                phase=2,
                start_iteration=pivot_count,
                scaled_lower=scaled_lower,
                coordinate_scale=coordinate_scale,
                linear=linear,
                constant=constant,
            )
        )
        # Each phase keeps at most the newest records; the combined history keeps the same cap.
        _keep_newest_records(history, options.history_limit)
        pivot_count += phase_two.pivot_count
        phase_two_status = phase_two.status
        status, message = phase_two.status, phase_two.message
    if dual is None:
        values = _tableau_values(tableau, basis)
        # Undo the shift, then the scale to keep finite bounds finite.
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
        if status is OptimizationStatus.UNBOUNDED and phase_two.ray is not None:
            direction = supplied.split_map @ (phase_two.ray[:dimension] * coordinate_scale)
            claim_failure = _unbounded_claim_failure(
                supplied.split_map @ candidate, direction, supplied
            )
            if claim_failure is None:
                unbounded_ray = direction
                message = (
                    "A feasible improving recession direction passed the supplied-model check."
                )
            else:
                status = phase_two_status = OptimizationStatus.NUMERICAL_ERROR
                message = claim_failure
        if status is OptimizationStatus.OPTIMAL:
            # The bounded solve checks directional reduced costs at each iteration.
            if (
                dual is None
                and failure is None
                and (
                    _improving_columns(tableau, basis, options.tolerance, objective_unit).size
                    or np.any(np.abs(tableau[-1, basis]) > options.tolerance)
                )
            ):
                failure = "The final simplex tableau failed dual optimality verification."
            if failure is None:
                verification = (
                    original_coefficients,
                    original_rhs,
                    cost,
                    basis,
                    values[:dimension],
                    coordinate_limits,
                    inequality_count,
                    options.tolerance,
                )
                failure, dual_certificate = _simplex_optimality_message(*verification)
                if failure is not None and dual is not None and basis.size == original_rhs.size:
                    # Near-zero least-squares multipliers can leave a negative residual
                    # on a column with no upper bound. Test a direct solve independently.
                    try:
                        direct = np.linalg.solve(original_coefficients[:, basis].T, cost[basis])
                    except np.linalg.LinAlgError:
                        pass
                    else:
                        failure, dual_certificate = _simplex_optimality_message(
                            *verification, multipliers=direct
                        )
            if failure is not None:
                status, message = OptimizationStatus.NUMERICAL_ERROR, failure
    objective_value = float(linear @ candidate + constant)
    # Caller-unit dual evidence. Supplied row i carries the tableau row sign_i * (A_i * s) / rho_i
    # and the cost is linear * s / objective_scale, so lambda_i = -w_i * sign_i * scale / rho_i.
    inequality_multipliers: FloatArray | None = None
    equality_multipliers: FloatArray | None = None
    dual_lower_bound: float | None = None
    if dual_certificate is not None:
        if np.all(np.isfinite(dual_certificate.multipliers)):
            # Multiply the binary mantissas (magnitudes in [0.5, 1)) and add the exponents. The
            # mantissa product stays in (0.25, 2), so only a multiplier outside the float64 range
            # overflows. Sequential products can overflow first: 2 * 1e308 / 1e308 gives inf.
            dual_mantissa, dual_exponent = np.frexp(-dual_certificate.multipliers * row_signs)
            scale_mantissa, scale_exponent = np.frexp(objective_scale)
            row_mantissa, row_exponent = np.frexp(row_scales)
            with np.errstate(over="ignore", under="ignore"):
                caller_multipliers = np.ldexp(
                    dual_mantissa * scale_mantissa / row_mantissa,
                    dual_exponent + scale_exponent - row_exponent,
                )
            inequality = caller_multipliers[: supplied.inequality_rhs.size]
            equality = caller_multipliers[inequality_count:]
            # A multiplier beyond the float64 range is unavailable evidence, not an infinite value.
            inequality_multipliers = inequality if np.all(np.isfinite(inequality)) else None
            equality_multipliers = equality if np.all(np.isfinite(equality)) else None
        if dual_certificate.dual_objective is not None:
            # In caller units: linear @ x + constant = scale * (cost @ z) + linear @ lower +
            # constant. A compensated sum keeps a small shift term when large products cancel.
            shift = float(_compensated_products(linear[None, :], bounds.lower)[0])
            bound = dual_certificate.dual_objective * objective_scale + shift + constant
            dual_lower_bound = bound if np.isfinite(bound) else None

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
        initial_design=initial,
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
    final_basis = None
    final_tableau = None
    if status is OptimizationStatus.OPTIMAL:
        final_basis = (
            dual.basis if dual is not None else _caller_basis(basis, redundant_equalities, supplied)
        )
        if final_basis is not None and options.retain_tableau:
            final_tableau = _caller_tableau(supplied, final_basis.columns)
    return LinearProgrammingResult(
        problem=problem,
        point=candidate,
        objective_value=objective_value,
        status=status,
        success=status is OptimizationStatus.OPTIMAL,
        message=message,
        n_iterations=pivot_count,
        counts=EvaluationCounts(subproblems=2 if phase_one_status is not None else 1),
        initial_point=initial,
        initial_objective_value=float(linear @ initial + constant),
        history=tuple(history),
        feasible=feasible,
        # Report slack in the shared caller layout: inequality rows, then x - lower and
        # upper - x for every variable. The tableau rows for finite upper bounds are internal.
        slack_values=slack_values,
        phase_one_status=phase_one_status,
        phase_two_status=phase_two_status,
        inequality_multipliers=inequality_multipliers,
        equality_multipliers=equality_multipliers,
        dual_lower_bound=dual_lower_bound,
        duality_gap=None if dual_lower_bound is None else objective_value - dual_lower_bound,
        dual_certificate=dual_certificate,
        unbounded_ray=unbounded_ray,
        infeasibility_certificate=infeasibility_certificate,
        infeasibility_candidates=infeasibility_candidates,
        basis=final_basis,
        tableau=final_tableau,
    )


def _upper_columns(model: _CallerModel) -> IntArray:
    """Return original design indices in the order of the added upper-bound rows."""
    free = ~np.isfinite(model.bounds.lower)
    finite = np.isfinite(model.bounds.upper)
    return np.concatenate((np.flatnonzero(free & finite), np.flatnonzero(~free & finite)))


def _caller_basis(
    basis: IntArray, redundant_equalities: list[int], model: _CallerModel
) -> SimplexBasis | None:
    """Remove split columns and bound rows from the cold basis.

    An upper row has only two possible basic variables, its design column and its slack.
    If the slack is nonbasic, the design column becomes a nonbasic at its upper bound.
    """
    n, dimension = model.split_map.shape
    count = model.inequality_rhs.size
    upper = _upper_columns(model)
    at_upper = np.zeros(n, dtype=bool)
    upper_slacks = dimension + count + np.arange(upper.size)
    at_upper[upper] = ~np.isin(upper_slacks, basis)
    original = np.concatenate((np.arange(n), np.flatnonzero(~np.isfinite(model.bounds.lower))))
    design = original[basis[basis < dimension]]
    slacks = basis[(basis >= dimension) & (basis < dimension + count)] - dimension
    redundant = np.asarray(redundant_equalities, dtype=np.int64)
    columns = np.concatenate((design[~at_upper[design]], n + slacks, n + count + redundant))
    if (
        np.any(redundant < 0)
        or columns.size != count + model.equality_rhs.size
        or np.unique(columns).size != columns.size
    ):
        return None
    return SimplexBasis(columns=columns, at_upper=at_upper, inequality_count=count)


def _certificate_basis(basis: SimplexBasis, model: _CallerModel) -> IntArray:
    """Restore the cold tableau column indices for the independent certificate solve."""
    n, dimension = model.split_map.shape
    columns = basis.columns
    design = columns[columns < n]
    slacks = columns[(columns >= n) & (columns < n + basis.inequality_count)] - n
    upper = _upper_columns(model)
    upper_slacks = dimension + basis.inequality_count + np.arange(upper.size)
    # Either part of a free column gives the same dual equation up to a sign.
    upper_basis = np.where(basis.at_upper[upper], upper, upper_slacks)
    return np.concatenate((design, dimension + slacks, upper_basis))


def _split_values(point: FloatArray, model: _CallerModel) -> FloatArray:
    """Represent a supplied point in the nonnegative split used by the cold certificate."""
    free = ~np.isfinite(model.bounds.lower)
    design = point.copy()
    design[free] = np.maximum(0.0, design[free])
    return np.concatenate((design, np.maximum(0.0, -point[free])))


def _caller_tableau(model: _CallerModel, columns: IntArray) -> FloatArray | None:
    """Solve for constraint rows in supplied units, without accumulated pivot error."""
    rows = np.vstack((model.inequality_matrix, model.equality_matrix))
    rhs = np.concatenate((model.inequality_rhs, model.equality_rhs))
    augmented = np.column_stack((rows, np.eye(rhs.size), rhs))
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            result = np.linalg.solve(augmented[:, columns], augmented)
    except np.linalg.LinAlgError:
        return None
    return result if np.all(np.isfinite(result)) else None


@dataclass(frozen=True, slots=True)
class _BoundedSolve:
    """A dual simplex candidate before the independent primal and dual checks."""

    basis: SimplexBasis
    initial: FloatArray
    point: FloatArray
    history: list[SimplexIteration]
    pivot_count: int
    status: OptimizationStatus
    message: str
    certificate: InfeasibilityCertificate | None


def _dual_contradiction(row: FloatArray, model: _CallerModel) -> InfeasibilityCertificate | None:
    """Test the signed inverse-basis row of a blocked basic variable against the model."""
    count = model.inequality_rhs.size
    inequality = np.maximum(row[:count], 0.0)
    equality = row[count:]
    for left, right in (_short_multipliers(inequality, equality), (inequality, equality)):
        contradiction, _ = _verified_contradiction(left, right, model)
        if contradiction is not None:
            return InfeasibilityCertificate(
                inequality_multipliers=left,
                equality_multipliers=right,
                contradiction=contradiction,
            )
    return None


def _bounded_dual(
    model: _CallerModel, constant: float, start: SimplexBasis, options: SimplexOptions
) -> _BoundedSolve | None:
    """Restore primal feasibility by dual pivots on the supplied box.

    A singular or dual-infeasible starting basis declines the warm start before any pivot.
    Later failures keep the pivot count and diagnostics.
    """
    n = model.linear.size
    count = model.inequality_rhs.size
    equalities = model.equality_rhs.size
    extra = count - start.inequality_count
    if (
        n != start.at_upper.size
        or extra < 0
        or equalities != start.columns.size - start.inequality_count
    ):
        raise ValueError("warm_start must match the variables, equalities and prior inequalities.")

    # Each new inequality gets a basic slack. Equality slacks move past the new columns.
    columns = start.columns.copy()
    columns[columns >= n + start.inequality_count] += extra
    columns = np.concatenate((columns, n + np.arange(start.inequality_count, count)))
    rows = _caller_tableau(model, columns)
    if rows is None:
        return None
    lower = np.concatenate((model.bounds.lower, np.zeros(count + equalities)))
    upper = np.concatenate((model.bounds.upper, np.full(count, np.inf), np.zeros(equalities)))
    cost = np.concatenate((model.linear, np.zeros(count + equalities)))
    tableau = _canonical_tableau(rows, cost, columns)
    at_upper = np.concatenate((start.at_upper, np.zeros(count + equalities, dtype=bool)))
    at_upper &= np.isfinite(upper)
    at_upper |= ~np.isfinite(lower) & (upper < 0.0)
    at_upper[columns] = False

    def bounded_values() -> FloatArray:
        """Substitute nonbasic bounds into the rows to recover basic values."""
        values = np.where(at_upper, upper, np.where(np.isfinite(lower), lower, 0.0))
        values[columns] = 0.0
        values[columns] = _compensated_products(tableau[:-1], np.r_[-values, 1.0])
        return values

    values = bounded_values()
    if not np.all(np.isfinite(tableau)) or not np.all(np.isfinite(values)):
        return None
    initial = values[:n].copy()
    scale = _simplex_coordinate_scale(model.bounds)
    units = np.concatenate(
        (
            scale,
            np.abs(model.inequality_matrix) @ scale,
            np.abs(model.equality_matrix) @ scale,
        )
    )
    pivot_count = 0
    history: list[SimplexIteration] = []
    certificate = None
    status = OptimizationStatus.NUMERICAL_ERROR
    message = "A dual simplex pivot lost numerical accuracy."
    while True:
        if not np.all(np.isfinite(values)):
            break
        nonbasic = np.ones(cost.size, dtype=bool)
        nonbasic[columns] = False
        increase = nonbasic & (values < upper)
        decrease = nonbasic & (values > lower)
        reduced = -tableau[-1, :-1]
        # A small unit cost can buy a large improvement on a wide interval.
        # Only the terms of this column can cancel in its reduced cost.
        with np.errstate(over="ignore", invalid="ignore"):
            terms = np.abs(cost) + np.abs(cost[columns]) @ np.abs(tableau[:-1, :-1])
        if not np.all(np.isfinite(terms)):
            if pivot_count == 0:
                return None
            message = "The dual reduced-cost scale exceeds finite precision."
            break
        margin = options.tolerance * terms
        if np.any((increase & (reduced < -margin)) | (decrease & (reduced > margin))):
            if pivot_count == 0:
                return None
            message = "A dual simplex pivot lost dual feasibility."
            break

        # Dantzig takes the largest violation. Bland takes the lowest basic column index.
        below = lower[columns] - values[columns]
        above = values[columns] - upper[columns]
        violation = np.maximum(below, above)
        allowance = options.tolerance * np.maximum(units[columns], np.abs(values[columns]))
        violated = np.flatnonzero(violation > allowance)
        if not violated.size:
            status = OptimizationStatus.OPTIMAL
            message = "The bounded dual simplex restored primal feasibility."
            break
        priority = columns if options.pivot_rule == "bland" else -violation
        leaving = int(violated[np.argmin(priority[violated])])
        sign = 1.0 if below[leaving] > 0 else -1.0

        # Increasing column j changes the leaving variable by -tableau[leaving, j].
        # A nonbasic at its upper bound must decrease, reversing both rate and cost.
        rate = -sign * tableau[leaving, :-1]
        eligible = np.flatnonzero((increase & (rate > 0)) | (decrease & (rate < 0)))
        if not eligible.size:
            inverse_row = tableau[leaving, n:-1]
            certificate = _dual_contradiction(sign * inverse_row, model)
            if certificate is None:
                message = "The blocked dual simplex row failed the separating certificate check."
            else:
                status = OptimizationStatus.INFEASIBLE
                message = "A blocked dual simplex row proved infeasibility."
            break
        if pivot_count >= options.max_iterations:
            status = OptimizationStatus.MAX_ITERATIONS
            message = "The maximum number of dual simplex pivots was reached."
            break
        with np.errstate(over="ignore"):
            ratios = np.maximum(0.0, reduced[eligible] / rate[eligible])
        best = int(np.argmin(ratios))
        if not np.isfinite(ratios[best]):
            message = "The dual ratio exceeds finite precision."
            break
        entering = int(eligible[best])
        # A basis solve can turn a zero into a small entry of either sign.
        # Compare with this column, so rescaling the variable rescales the test.
        column_scale = float(np.max(np.abs(tableau[:-1, entering])))
        if abs(rate[entering]) <= np.sqrt(np.finfo(float).eps) * column_scale:
            if pivot_count == 0:
                return None
            # The leaving row may prove infeasibility even when cancellation
            # left a tiny coefficient. Check the original rows before deciding.
            certificate = _dual_contradiction(sign * tableau[leaving, n:-1], model)
            if certificate is not None:
                status = OptimizationStatus.INFEASIBLE
                message = "A blocked dual simplex row proved infeasibility."
            else:
                message = "A dual simplex pivot was too small relative to its column."
            break
        try:
            tableau = _pivot_tableau(tableau, leaving, entering)
        except FloatingPointError as error:
            message = str(error)
            break
        at_upper[columns[leaving]] = sign < 0.0
        at_upper[entering] = False
        columns[leaving] = entering
        # Reprice from the current basis. Updating the old prices can leave a
        # nonzero reduced cost even when every contributing term is now zero.
        tableau = _canonical_tableau(tableau[:-1], cost, columns)
        pivot_count += 1
        values = bounded_values()
        if options.history_limit != 0:
            objective = float(model.linear @ values[:n])
            history.append(
                SimplexIteration(
                    iteration=pivot_count,
                    point=values[:n],
                    objective_value=objective + constant,
                    tableau=tableau if options.retain_tableau else None,
                    phase=2,
                    entering_variable=entering,
                    leaving_row=leaving,
                    basis=columns,
                    tableau_objective=objective,
                    at_upper=at_upper[:n],
                )
            )
            _keep_newest_records(history, options.history_limit)

    return _BoundedSolve(
        SimplexBasis(columns=columns, at_upper=at_upper[:n], inequality_count=count),
        initial,
        values[:n],
        history,
        pivot_count,
        status,
        message,
        certificate,
    )


def _compensated_products(matrix: FloatArray, vector: FloatArray) -> FloatArray:
    """Return ``matrix @ vector`` as if computed in twice the working precision (Dot2 method).

    Veltkamp splitting and the Dekker product recover the rounding remainder of each product, and
    an error-free addition recovers the remainder of each sum. The remainders are added at the
    end, so a small term survives the cancellation of large terms. Zero entries of ``vector`` add
    nothing, so an all-zero vector gives exact zeros.

    Parameters
    ----------
    matrix : FloatArray
        Finite coefficients, shape (n_rows, n_columns). n_rows can be zero.
    vector : FloatArray
        Finite values, shape (n_columns,).

    Returns
    -------
    FloatArray
        Products, shape (n_rows,). Splitting overflows for a magnitude near 1e300; that product
        then keeps its ordinary rounding. A sum beyond the float64 range gives a nonfinite entry.
    """
    total = np.zeros(matrix.shape[0])
    error = np.zeros(matrix.shape[0])
    split_factor = 134217729.0  # 2**27 + 1 splits a float64 into two halves of about 26 bits.
    with np.errstate(over="ignore", invalid="ignore"):
        for column in np.flatnonzero(vector):
            left = matrix[:, column]
            right = float(vector[column])
            left_carry = split_factor * left
            left_high = left_carry - (left_carry - left)
            left_low = left - left_high
            right_carry = split_factor * right
            right_high = right_carry - (right_carry - right)
            right_low = right - right_high
            product = left * right
            product_error = left_low * right_low - (
                ((product - left_high * right_high) - left_low * right_high) - left_high * right_low
            )
            next_total = total + product
            virtual_part = next_total - total
            sum_error = (total - (next_total - virtual_part)) + (product - virtual_part)
            error += np.where(np.isfinite(product_error), product_error, 0.0)
            error += np.where(np.isfinite(sum_error), sum_error, 0.0)
            total = next_total
        return total + error


def _basis_dual(coefficients: FloatArray, basis: IntArray, cost: FloatArray) -> FloatArray:
    """Solve ``B.T @ dual = cost[basis]`` for the basic columns B of the unpivoted rows.

    The unpivoted rows do not carry the rounding that the tableau accumulates over its pivots.
    Redundant rows leave the multipliers nonunique, so the function takes the minimum-norm
    least-squares solution and refines it three times.

    Parameters
    ----------
    coefficients : FloatArray
        Constraint rows without pivoting, shape (n_rows, n_columns).
    basis : IntArray
        Basic column per remaining tableau row. It can be empty.
    cost : FloatArray
        Cost per column, shape (n_columns,).

    Returns
    -------
    FloatArray
        One multiplier per row, shape (n_rows,); zeros for an empty basis.
    """
    if not basis.size:
        return np.zeros(coefficients.shape[0])
    basic_columns = coefficients[:, basis].T
    target = cost[basis]
    dual = np.linalg.lstsq(basic_columns, target, rcond=None)[0]
    # Refine the solution to reduce rounding residuals.
    # Retain small improving directions in coordinates without upper bounds.
    for _ in range(3):
        residual = target - basic_columns @ dual
        dual += np.linalg.lstsq(basic_columns, residual, rcond=None)[0]
    return dual


def _has_unsafe_product(left: FloatArray, right: FloatArray) -> bool:
    """Return True when a nonzero product underflows or overflows in float64 arithmetic.

    The floor ``2^54`` times the smallest normal float64 keeps the lowest bit of each product and
    of its size estimate. Without it, ``2^-1000 * 2^-75`` rounds to zero, so its sum and its size
    would both report zero for a nonzero term.

    Parameters
    ----------
    left, right : FloatArray
        Nonnegative factor magnitudes with a common broadcast shape.

    Returns
    -------
    bool
        True when a product of two nonzero factors lies outside the safe range.
    """
    with np.errstate(over="ignore", under="ignore"):
        product = left * right
    floor = float(np.finfo(np.float64).tiny) * 2.0**54
    nonzero = (left != 0.0) & (right != 0.0)
    return bool(np.any(nonzero & ((product < floor) | ~np.isfinite(product))))


def _exact_dot_sign(left: FloatArray, right: FloatArray) -> int | None:
    """Return the exact sign of ``left @ right``, or None when a product is unsafe.

    Rational arithmetic evaluates the sum without rounding. It has no unsafe product itself, but
    the float64 sums that use this sign do, so the function rejects one
    (:func:`_has_unsafe_product`).

    Parameters
    ----------
    left, right : FloatArray
        Finite factors of the products, shape (n_terms,).

    Returns
    -------
    int | None
        -1, 0, or +1, or None when a product is unsafe.
    """
    if _has_unsafe_product(np.abs(left), np.abs(right)):
        return None
    total = sum(
        (Fraction(float(a)) * Fraction(float(b)) for a, b in zip(left, right, strict=True)),
        Fraction(0),
    )
    return (total > 0) - (total < 0)


def _short_multipliers(
    inequality: FloatArray, equality: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return multipliers with their rounding noise removed, on a short binary grid.

    The function divides all multipliers by the smallest significant magnitude, rounds each ratio
    to a multiple of ``2^-20``, and clears a magnitude below ``2^-30`` of the largest one. Integer
    rows often have small rational multipliers. For example, the noisy multipliers
    ``[1 + 2^-52, 1, -1]`` become ``[1, 1, -1]``, which cancel exactly on a free coordinate. The
    result is only a candidate: :func:`_verified_contradiction` decides.

    Parameters
    ----------
    inequality, equality : FloatArray
        Multipliers of the supplied inequality and equality rows.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Rounded multipliers with the input shapes. All-zero input stays zero.
    """
    magnitude = np.abs(np.concatenate((inequality, equality)))
    largest = float(np.max(magnitude, initial=0.0))
    if largest == 0.0:
        return inequality, equality
    cutoff = 2.0**-30 * largest
    unit = float(np.min(magnitude[magnitude > cutoff]))
    grid = 2.0**20
    return (
        np.where(np.abs(inequality) > cutoff, np.round(inequality / unit * grid) / grid, 0.0),
        np.where(np.abs(equality) > cutoff, np.round(equality / unit * grid) / grid, 0.0),
    )


def _phase_one_candidates(
    coefficients: FloatArray,
    rhs: FloatArray,
    basis: IntArray,
    first_artificial: int,
    inequality_count: int,
    row_signs: FloatArray,
    row_scales: FloatArray,
    caller: _CallerModel,
    tolerance: float,
) -> tuple[InfeasibilityCandidate, ...]:
    """Build separating certificates from the Phase I dual in supplied units, and verify them.

    At a positive Phase I optimum, the multipliers ``dual`` satisfy ``dual @ column <= 0`` for
    each real column and ``dual @ rhs > 0``. With nonnegative variables, this contradicts
    ``coefficients @ z == rhs``. The multiplier of supplied row i is ``-dual_i * sign_i / scale_i``,
    because the tableau negated and scaled that row. The scaled rows are rounded, so these values
    alone prove nothing; :func:`_verified_contradiction` decides. The upper-bound rows give no
    multiplier, because the verifier minimizes over the box. The multiplier of a row with a basic
    slack is exactly zero, and the function sets it so.

    The verifier needs an exact coefficient sign on each coordinate without a bound in the
    descending direction. Rounding alone sets that sign on a basic column, whose reduced cost is
    zero. The function therefore tries two candidates that do not depend on that rounding:

    1. Short multipliers (:func:`_short_multipliers`). They cancel exactly when the true
       multipliers are small rational numbers. A free coordinate has no other way to pass.
    2. Multipliers with a small positive coefficient margin on every basic coordinate that has
       only a lower bound, so that the coefficient points to that bound beyond rounding. A margin
       can use up a very small separation.

    The loop stops at a candidate whose dual is not finite (not listed), at a listed candidate
    whose separation ``rhs @ dual`` is not above the tolerance (no verdict), or at the first
    verified candidate. Infeasibility is therefore proven exactly when the last listed candidate
    has a contradiction.

    Parameters
    ----------
    coefficients : FloatArray
        Scaled tableau rows before pivoting, with design, slack, and artificial columns.
    rhs : FloatArray
        Scaled nonnegative right-hand sides, shape (n_rows,).
    basis : IntArray
        Basic column per row at the end of Phase I.
    first_artificial : int
        Index of the first artificial column.
    inequality_count : int
        Number of leading tableau inequality rows, which own the slack columns.
    row_signs, row_scales : FloatArray
        Sign flip and positive scale of each tableau row, shape (n_rows,).
    caller : _CallerModel
        Supplied rows, bounds, and split map.
    tolerance : float
        Positive tolerance that the separation must exceed.

    Returns
    -------
    tuple[InfeasibilityCandidate, ...]
        Zero to two candidates in loop order, each with the multipliers that the verifier tested
        (short-grid for the first, unrounded for the margin candidate) and its verdict.
    """
    design_columns = first_artificial - inequality_count
    dimension = caller.split_map.shape[0]
    caller_rows = caller.inequality_rhs.size
    only_lower = np.isfinite(caller.bounds.lower) & ~np.isfinite(caller.bounds.upper)
    basic_design = basis[basis < dimension]
    margin_columns = basic_design[only_lower[basic_design]]
    slack_basis = basis[(basis >= design_columns) & (basis < first_artificial)]
    cost = np.zeros(coefficients.shape[1])
    cost[first_artificial:] = 1.0
    margin_size = 64.0 * 8.0 * (rhs.size + 1) * float(np.finfo(np.float64).eps)
    candidates: list[InfeasibilityCandidate] = []
    for margin in (0.0, margin_size):
        target = cost.copy()
        target[margin_columns] = -margin
        dual = _basis_dual(coefficients, basis, target)
        dual[slack_basis - design_columns] = 0.0
        if not np.all(np.isfinite(dual)):
            break
        separation = float(rhs @ dual)
        row_multipliers = -dual * row_signs / row_scales
        # The tableau inequality rows start with the supplied rows. Later rows hold upper bounds.
        inequality = np.maximum(row_multipliers[:caller_rows], 0.0)
        equality = row_multipliers[inequality_count:]
        if margin == 0.0:
            inequality, equality = _short_multipliers(inequality, equality)
        if not separation > tolerance:
            candidates.append(
                InfeasibilityCandidate(
                    separation=separation,
                    inequality_multipliers=inequality,
                    equality_multipliers=equality,
                    contradiction=None,
                    stationarity_residual=None,
                )
            )
            break
        contradiction, stationarity_residual = _verified_contradiction(inequality, equality, caller)
        candidates.append(
            InfeasibilityCandidate(
                separation=separation,
                inequality_multipliers=inequality,
                equality_multipliers=equality,
                contradiction=contradiction,
                stationarity_residual=stationarity_residual,
            )
        )
        if contradiction is not None:
            break
    return tuple(candidates)


def _verified_contradiction(
    inequality: FloatArray, equality: FloatArray, caller: _CallerModel
) -> tuple[float | None, float | None]:
    """Prove a contradiction from multipliers with the supplied coefficients and right-hand sides.

    The combination of the rows gives ``g @ x <= R`` for every feasible x, so ``min(g @ x) > R``
    over the box is a contradiction. Compensated sums evaluate g and R, because their terms cancel
    by design. A bound row with a multiplier ``v >= 0`` would subtract ``v * (u_j - x_j) >= 0``
    from the contradiction at each box point, so bounds enter only through the minimum.

    The exact sign of each ``g_j`` selects its descending direction. A term ``g_j * x_j`` has the
    minimum ``g_j * endpoint`` when the box has a finite endpoint in that direction; otherwise the
    proof fails. A small remainder is not harmless: the rows ``8 * x1 + (8 + 2^-49) * x2 = 8`` and
    ``5 * x1 + (5 + 2^-50) * x2 = 4`` admit the distant point [-2^52, 2^52] exactly, although
    rounded multipliers suggest a contradiction.

    The contradiction ``min(g @ x) - R`` must exceed the coefficient-evaluation error
    ``8 * (rows + 1) * eps * sum(abs(terms)) * abs(endpoint)`` of each minimum term, and the same
    relative bound on R and on the minimum terms. An unsafe product (:func:`_has_unsafe_product`)
    rejects the proof. For example, the rows ``2^-1000 * x = 2^-500`` and ``x = 2^500`` are
    feasible, but the multiplier ``-2^-75`` gives a coefficient that underflows to zero and
    leaves only ``R = -2^-575``.

    Parameters
    ----------
    inequality, equality : FloatArray
        Multipliers of the supplied inequality and equality rows. The inequality multipliers are
        nonnegative.
    caller : _CallerModel
        Supplied rows and bounds.

    Returns
    -------
    contradiction : float | None
        Positive contradiction ``min(g @ x) - R``, or None when the proof is uncertain.
    stationarity_residual : float | None
        Diagnostic that does not change the verdict: the largest ``|g_j| / term_size_j``, with
        ``term_size_j = sum_i |A_ij| |y_i|``, over the coordinates without a finite endpoint in
        the descending direction of the rounded ``g_j``. Such a coordinate must cancel exactly
        for a proof. Zero means that no such coordinate exists. None when an unsafe product in R
        stopped the verifier, or when R, a coefficient ``g_j``, or a term size is not finite.
    """
    bounds = caller.bounds
    rows = np.vstack((caller.inequality_matrix, caller.equality_matrix))
    right_side = np.concatenate((caller.inequality_rhs, caller.equality_rhs))
    multipliers = np.concatenate((inequality, equality))
    roundoff = 8.0 * (multipliers.size + 1) * float(np.finfo(np.float64).eps)
    if _has_unsafe_product(np.abs(right_side), np.abs(multipliers)):
        return None, None
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        combined = float(_compensated_products(right_side[None, :], multipliers)[0])
        remainder = _compensated_products(rows.T, multipliers)
        term_size = np.abs(rows.T) @ np.abs(multipliers)
        stationarity_residual: float | None = None
        if (
            np.isfinite(combined)
            and np.all(np.isfinite(remainder))
            and np.all(np.isfinite(term_size))
        ):
            # A coefficient whose descending direction has no finite endpoint must cancel.
            no_endpoint = ((remainder > 0.0) & ~np.isfinite(bounds.lower)) | (
                (remainder < 0.0) & ~np.isfinite(bounds.upper)
            )
            stationarity_residual = float(
                np.max(np.abs(remainder[no_endpoint]) / term_size[no_endpoint], initial=0.0)
            )
        minimum = 0.0
        size = float(np.abs(right_side) @ np.abs(multipliers))
        for column in range(bounds.lower.size):
            sign = _exact_dot_sign(rows[:, column], multipliers)
            if sign is None:
                return None, stationarity_residual
            if sign == 0:
                continue
            endpoint = float(bounds.lower[column] if sign > 0 else bounds.upper[column])
            if not np.isfinite(endpoint):
                return None, stationarity_residual
            term = float(remainder[column]) * endpoint
            minimum += term - roundoff * float(term_size[column]) * abs(endpoint)
            size += abs(term)
        contradiction = minimum - combined
        # A nonfinite value fails this comparison, so it cannot prove a contradiction.
        return (contradiction if contradiction > roundoff * size else None), stationarity_residual


def _unbounded_claim_failure(
    point: FloatArray, direction: FloatArray, model: _CallerModel
) -> str | None:
    """Return why a proposed unbounded ray fails on the supplied model, or None when it passes.

    The origin must meet each row and bound within rounding. The direction must have
    ``A @ d <= 0``, ``E @ d == 0``, ``d_j >= 0`` on a finite lower bound, ``d_j <= 0`` on a finite
    upper bound, and a strictly negative objective slope. Then ``point + t * d`` stays feasible
    for every ``t >= 0``, and the objective has no lower limit.

    The origin and the objective slope use the cancellation error bound
    ``8 * (n_variables + 2) * eps * sum(abs(terms))``. An origin passes within this bound, because
    its exact residual cannot be told apart from zero. The bound is relative, so the rows
    ``x1 = 0`` and ``x1 = 1e-14`` fail at the origin ``x1 = 0``, while ``3 * x1 = 1`` passes at
    the rounded origin. The slope must lie below minus its bound. Thus ``c = [2, -1, 1]``,
    ``A = [[-2, 0, 1], [-2, 3, -5]]``, ``b = 0``, ``x >= 0``, with ``d = [1, 4, 2]``, fails:
    rounding removed a blocking coefficient, and the slope is exactly zero.

    The row slopes use exact signs (:func:`_exact_dot_sign`), because a ray goes to any distance,
    so a rounding-level slope grows without limit. The free problem ``c = [-1, 0]``,
    ``E = [[1, 1 + 2^-52], [1, 1]]``, ``d = 0`` forces ``x = 0``, although a computed direction
    near ``[1, -1]`` has only a rounding-level slope.

    The origin check stays relative, because the solver defines feasible by a relative
    tolerance. This gives the limit of the module docstring: ``c = [0, -1]``,
    ``E = [[3, 0], [3, 0]]``, ``d = [1, 1 + 2^-51]`` reports UNBOUNDED, although no exact point
    meets both rows.

    An unsafe product (:func:`_has_unsafe_product`) or a nonfinite value fails the claim, because
    an infinite error bound would accept any residual.

    Parameters
    ----------
    point : FloatArray
        Origin in supplied coordinates, shape (n_variables,).
    direction : FloatArray
        Proposed recession direction in supplied coordinates, shape (n_variables,).
    model : _CallerModel
        Supplied objective, rows, and bounds.

    Returns
    -------
    str | None
        Message for the first failed check, or None when the claim passes.
    """
    roundoff = 8.0 * (point.size + 2) * float(np.finfo(np.float64).eps)
    bounds = model.bounds
    if not np.all(np.isfinite(point)) or not np.all(np.isfinite(direction)):
        return "The proposed unbounded ray has a nonfinite origin or direction."
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for matrix, rhs, is_equality in (
            (model.inequality_matrix, model.inequality_rhs, False),
            (model.equality_matrix, model.equality_rhs, True),
        ):
            terms = np.column_stack((matrix, rhs))
            vector = np.r_[point, -1.0]
            if _has_unsafe_product(np.abs(terms), np.abs(vector)):
                return "The origin of the proposed unbounded ray has an unsafe product."
            value = _compensated_products(terms, vector)
            size = np.abs(terms) @ np.abs(vector)
            if not np.all(np.isfinite(value)) or not np.all(np.isfinite(size)):
                return "The origin of the proposed unbounded ray has a nonfinite row sum."
            excess = np.abs(value) if is_equality else value
            if not np.all(excess <= roundoff * size):
                return "The origin of the proposed unbounded ray fails a supplied row."
            for row in matrix:
                sign = _exact_dot_sign(row, direction)
                if sign is None or sign > 0 or (is_equality and sign != 0):
                    return "The direction of the proposed unbounded ray fails an exact row sign."
        lower_gap = roundoff * (np.abs(point) + np.abs(bounds.lower))
        upper_gap = roundoff * (np.abs(point) + np.abs(bounds.upper))
        below = np.isfinite(bounds.lower) & ~(point >= bounds.lower - lower_gap)
        above = np.isfinite(bounds.upper) & ~(point <= bounds.upper + upper_gap)
        if np.any(below | above):
            return "The origin of the proposed unbounded ray fails a supplied bound."
        if np.any(np.isfinite(bounds.lower) & (direction < 0.0)) or np.any(
            np.isfinite(bounds.upper) & (direction > 0.0)
        ):
            return "The proposed unbounded ray leaves a supplied bound."
        if _has_unsafe_product(np.abs(model.linear), np.abs(direction)):
            return "The slope of the proposed unbounded ray has an unsafe product."
        slope = float(_compensated_products(model.linear[None, :], direction)[0])
        slope_error = roundoff * float(np.abs(model.linear) @ np.abs(direction))
        if not slope < -slope_error:
            return "The proposed unbounded ray has no objective descent beyond rounding."
    return None


def _simplex_coordinate_limits(
    inequalities: FloatArray,
    inequality_rhs: FloatArray,
    equalities: FloatArray,
    equality_rhs: FloatArray,
    widths: FloatArray,
) -> FloatArray:
    """Return the largest movement of each tableau coordinate that the widths and rows allow.

    A row ``a @ y <= b`` (or an equality) with ``a >= 0``, ``b >= 0``, and ``y >= 0`` implies
    ``y_i <= b / a_i`` for each ``a_i > 0``. An equality row with only nonpositive coefficients is
    negated first. Each implied limit is rounded upward, so rounding cannot exclude a feasible
    boundary. Only the dual certificate uses these limits.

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
    # Flip each equality row whose coefficients are all nonpositive.
    flip = np.all(equalities <= 0.0, axis=1)
    rows = np.vstack((inequalities, np.where(flip[:, None], -equalities, equalities)))
    rhs = np.concatenate((inequality_rhs, np.where(flip, -equality_rhs, equality_rhs)))
    # Keep the rows with a >= 0 and b >= 0; ``~(rhs < 0)`` also keeps a NaN right side.
    eligible = ~(rhs < 0.0) & np.all(rows >= 0.0, axis=1)
    rows, rhs = rows[eligible], rhs[eligible]
    # Each positive coefficient implies y_i <= b / a_i; other entries imply no limit.
    positive = rows > 0.0
    implied = np.full(rows.shape, np.inf)
    with np.errstate(over="ignore"):
        np.divide(np.broadcast_to(rhs[:, None], rows.shape), rows, out=implied, where=positive)
    implied[positive] = np.nextafter(implied[positive], np.inf)
    limits: FloatArray = np.minimum(widths, np.min(implied, axis=0, initial=np.inf))
    return limits


def _simplex_coordinate_scale(bounds: Bounds) -> FloatArray:
    """Return the scale s of each coordinate: one coordinate unit is its bound width.

    - ``s_j = upper_j - lower_j`` when that width is finite and positive;
    - ``s_j = max(|lower_j|, |upper_j|)`` when both bounds are finite but their width overflows
      the float64 range (for example [-1e308, 1e308]);
    - ``s_j = 1`` otherwise: an infinite upper bound, a fixed coordinate (zero width), or a
      split part of a free coordinate.

    A bounded coordinate then moves over [0, 1], or [0, 2] after an overflowing width. An
    unbounded coordinate keeps the scale one. Its small slope stays material through the
    attainable gain (:func:`_improving_columns`), because ``cost * maximum_step`` does not change
    under column scaling.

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
    *,
    multipliers: FloatArray | None = None,
) -> tuple[str | None, SimplexDualCertificate]:
    """Run the dual certificate; return its failure message (None when it passes) and evidence.

    :class:`SimplexDualCertificate` states the certificate and its gap test. A negative residual
    cost on a coordinate without a movement limit makes the dual bound minus infinity, so the
    certificate fails. A residual cost within its own roundoff,
    ``8 * (n_rows + 1) * eps * (|cost_j| + |A_j| @ |dual|)`` for the column ``A_j``, counts as
    zero. Without this allowance, a basic or free coordinate, whose exact residual cost is zero,
    would fail at random.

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
    multipliers : FloatArray | None
        Alternate dual candidate, one multiplier per row. None uses the refined basis solve.

    Returns
    -------
    message : str | None
        Failure message, or None when the dual lower bound certifies the candidate value.
    certificate : SimplexDualCertificate
        Evidence of the check, also when it failed.
    """
    dual = _basis_dual(coefficients, basis, cost) if multipliers is None else multipliers.copy()
    dimension = point.size
    slack_signs = np.diag(coefficients[:inequality_count, dimension:])
    invalid_sign = dual[:inequality_count] * slack_signs > 0.0
    dual[:inequality_count][invalid_sign] = 0.0
    residual_cost = cost[:dimension] - coefficients[:, :dimension].T @ dual
    evidence = SimplexDualCertificate(
        primal_objective=None,
        dual_objective=None,
        gap=None,
        multipliers=dual,
        residual_costs=residual_cost,
        coordinate_limits=limits,
        certified=False,
    )
    if not np.all(np.isfinite(dual)) or not np.all(np.isfinite(residual_cost)):
        return "The simplex dual certificate contains nonfinite values.", evidence
    roundoff = (
        8.0
        * (rhs.size + 1)
        * np.finfo(np.float64).eps
        * (np.abs(cost[:dimension]) + np.abs(coefficients[:, :dimension]).T @ np.abs(dual))
    )
    negative = residual_cost < 0.0
    unbounded = ~np.isfinite(limits)
    if np.any(negative & unbounded & (residual_cost < -roundoff)):
        return "An unbounded coordinate prevents a verified simplex dual lower bound.", evidence
    bounded_negative = negative & ~unbounded
    dual_value = float(rhs @ dual + residual_cost[bounded_negative] @ limits[bounded_negative])
    primal_value = float(cost[:dimension] @ point)
    gap = primal_value - dual_value
    scale = max(1.0, abs(primal_value), abs(dual_value))
    certified = bool(np.isfinite(gap) and abs(gap) <= tolerance * scale)
    evidence = replace(
        evidence,
        primal_objective=primal_value,
        dual_objective=dual_value,
        gap=gap,
        certified=certified,
    )
    if not certified:
        return "The simplex primal/dual objective gap exceeds tolerance.", evidence
    return None, evidence


def _canonical_tableau(rows: FloatArray, cost: FloatArray, basis: IntArray) -> FloatArray:
    """Append the reduced-cost row of ``cost`` for the given basis.

    The row starts as ``-cost`` and gets the basic costs eliminated with the constraint rows. A
    positive entry then marks a column whose entry decreases the objective.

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
    """Return a new tableau after one Gauss--Jordan pivot.

    Any finite nonzero pivot is accepted; the pivot rules choose it, so no magnitude cutoff
    applies here. A nonfinite result is rejected, because it no longer represents an equivalent
    system of rows.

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
    # Gauss--Jordan elimination of the entering column from all other rows at once: each row r
    # loses result[r, entering] times the normalized pivot row. This is one rank-one update with
    # the same product and subtraction per entry as a loop over the rows.
    others = np.arange(result.shape[0]) != leaving
    result[others] -= np.outer(result[others, entering], result[leaving])
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("The simplex pivot produced nonfinite values.")
    return result


def _tableau_values(tableau: FloatArray, basis: IntArray) -> FloatArray:
    """Return the value of every tableau variable: the row value if basic, else zero.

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
    tableau: FloatArray,
    basis: IntArray,
    dimension: int,
    entering: int,
    leaving: int,
    count: int,
    retain_tableau: bool,
) -> _TableauPivot:
    """Return the snapshot of one completed pivot.

    The snapshot shares the tableau array without a copy, because :func:`_pivot_tableau` returns
    a new array for every pivot and no later step writes into a tableau. The basis is copied,
    because the solve updates it in place.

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
    count : int
        Positive number of pivots of this phase up to and including this pivot.
    retain_tableau : bool
        Whether the record keeps the tableau; False stores None.

    Returns
    -------
    _TableauPivot
        Pivot state with the shared tableau (or None) and an independent basis.
    """
    return _TableauPivot(
        tableau if retain_tableau else None,
        _tableau_values(tableau, basis)[:dimension],
        float(tableau[-1, -1]),
        entering,
        leaving,
        basis.copy(),
        count,
    )


def _keep_newest_records(history: list[SimplexIteration], limit: int | None) -> None:
    """Delete the oldest records of ``history`` in place, so that at most ``limit`` remain.

    Parameters
    ----------
    history : list[SimplexIteration]
        Pivot records in iteration order.
    limit : int | None
        Largest number of records, at least 0. None keeps all.
    """
    if limit is not None and len(history) > limit:
        del history[: len(history) - limit]


def _improving_columns(
    tableau: FloatArray, basis: IntArray, tolerance: float, objective_unit: float
) -> IntArray:
    """Return the nonbasic columns whose positive reduced cost is material (module, Pivot rules).

    A positive reduced cost is material when it exceeds ``tolerance`` times the largest
    reduced-cost magnitude of the row. A smaller positive cost is material when the largest step
    that the ratio test allows changes the objective by more than
    ``tolerance * max(objective_unit, |objective|)``, or when no row blocks the column. Here the
    objective is the tableau objective, which excludes the objective constant and the lower-bound
    shift, so a constant offset never changes a pivot.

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
        Positive tableau value of one objective unit, the floor of the gain test: 1 in Phase I,
        and ``1 / objective_scale`` in Phase II, which divides its costs by their largest
        magnitude ``objective_scale``.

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
    candidates = np.flatnonzero(nonbasic & (costs > 0.0) & ~improving)
    if candidates.size:
        # An unblocked column is material even when an overflowing tolerance is infinite.
        steps = _maximum_steps(tableau, basis, candidates)
        improving[candidates] = ~np.isfinite(steps) | (costs[candidates] * steps > gain_tolerance)
    return np.flatnonzero(improving)


def _maximum_steps(tableau: FloatArray, basis: IntArray, columns: IntArray) -> FloatArray:
    """Return the largest ratio-test step along each column.

    The largest step of a column is the smallest ``max(rhs, 0) / coefficient`` over its positive
    coefficients, and infinity when no row blocks it. The attainable gain of a column with a
    positive reduced cost is that cost times this step.

    Parameters
    ----------
    tableau : FloatArray
        Canonical tableau with the reduced-cost row last and the right-hand side last.
    basis : IntArray
        Basic column of each constraint row.
    columns : IntArray
        Nonbasic columns with positive reduced costs.

    Returns
    -------
    FloatArray
        Nonnegative step per column, shape (n_columns,); infinite for an unblocked column.
    """
    coefficients = tableau[: basis.size, columns]
    positive = coefficients > 0.0
    steps = np.full(coefficients.shape, np.inf)
    rhs = np.broadcast_to(np.maximum(tableau[: basis.size, -1], 0.0)[:, None], steps.shape)
    np.divide(rhs, coefficients, out=steps, where=positive)
    maximum_steps: FloatArray = np.min(steps, axis=0, initial=np.inf)
    return maximum_steps


def _largest_gain_column(tableau: FloatArray, basis: IntArray) -> IntArray:
    """Return the nonbasic column with the largest positive attainable gain (module, Pivot rules).

    Parameters
    ----------
    tableau : FloatArray
        Canonical tableau with the reduced-cost row last and the right-hand side last.
    basis : IntArray
        Basic column of each constraint row.

    Returns
    -------
    IntArray
        That one column index, or an empty array when no column has a positive gain.
    """
    costs = tableau[-1, :-1]
    nonbasic = np.ones(costs.size, dtype=bool)
    nonbasic[basis] = False
    candidates = np.flatnonzero(nonbasic & (costs > 0.0))
    if not candidates.size:
        return candidates
    gains = costs[candidates] * _maximum_steps(tableau, basis, candidates)
    best = int(np.argmax(gains))
    return candidates[best : best + 1] if gains[best] > 0.0 else candidates[:0]


def _solve_tableau(
    tableau: FloatArray,
    basis: IntArray,
    options: SimplexOptions,
    objective_unit: float,
    certificate_fails: Callable[[FloatArray, IntArray], bool] | None = None,
) -> _TableauSolve:
    """Pivot one simplex phase until no column is material, a ray, a failed pivot, or the budget.

    The pivot rules are those of the module docstring. The ratio test uses the positive
    coefficients of the entering column and treats ratios within ``tolerance * |minimum ratio|``
    of the minimum as ties.

    Parameters
    ----------
    tableau : FloatArray
        Canonical tableau with the reduced-cost row last.
    basis : IntArray
        Basic column of each constraint row.
    options : SimplexOptions
        Solver options; ``max_iterations`` is the pivot budget of this phase.
    objective_unit : float
        Tableau value of one objective unit; see :func:`_improving_columns`.
    certificate_fails : Callable[[FloatArray, IntArray], bool] | None
        Dual certificate test of a tableau and its basis, True when the certificate fails. When
        given, a failed certificate continues the phase with a certificate pivot (module, Pivot
        rules). None stops at the first tableau without a material column.

    Returns
    -------
    _TableauSolve
        End state with status OPTIMAL, MAX_ITERATIONS, UNBOUNDED (with the proposed ray, which
        the caller verifies), or NUMERICAL_ERROR. OPTIMAL means only that the pivot rules stop;
        the caller still checks the certificate.
    """
    current = tableau.copy()
    current_basis = basis.copy()
    # A bounded deque drops the oldest snapshot, so the phase holds at most the cap at any time.
    pivots: deque[_TableauPivot] = deque(maxlen=options.history_limit)
    pivot_count = 0
    # After the first certificate pivot, the budget ends the phase as a stop: the caller's
    # certificate check, not the material columns that the pivot exposed, decides the status.
    certificate_continuation = False
    # Design-variable columns precede slack and artificial-variable columns.
    # Retain all columns in snapshots. Select design columns for the public result.
    while True:
        improving = _improving_columns(current, current_basis, options.tolerance, objective_unit)
        # Certificate pivot: immaterial gains of several columns can add up past the
        # certificate tolerance. Without a gain or a pivot left, the caller reports the failure.
        if (
            not improving.size
            and certificate_fails is not None
            and certificate_fails(current, current_basis)
        ):
            improving = _largest_gain_column(current, current_basis)
            certificate_continuation = True
        if not improving.size or (
            certificate_continuation and pivot_count >= options.max_iterations
        ):
            return _TableauSolve(
                current,
                tuple(pivots),
                pivot_count,
                OptimizationStatus.OPTIMAL,
                "An optimal simplex tableau was reached.",
                current_basis,
            )
        if pivot_count >= options.max_iterations:
            return _TableauSolve(
                current,
                tuple(pivots),
                pivot_count,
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
            # Entering by one unit moves each basic variable by minus its column coefficient.
            ray = np.zeros(current.shape[1] - 1)
            ray[entering] = 1.0
            ray[current_basis] = -column
            return _TableauSolve(
                current,
                tuple(pivots),
                pivot_count,
                OptimizationStatus.UNBOUNDED,
                "No leaving row exists for an improving direction.",
                current_basis,
                ray,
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
                pivot_count,
                OptimizationStatus.NUMERICAL_ERROR,
                str(error),
                current_basis,
            )
        current_basis[leaving] = entering
        pivot_count += 1
        if options.history_limit != 0:
            pivots.append(
                _pivot_snapshot(
                    current,
                    current_basis,
                    current.shape[1] - 1,
                    entering,
                    leaving,
                    pivot_count,
                    options.retain_tableau,
                )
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
    """Convert pivot snapshots to :class:`SimplexIteration` records in caller coordinates.

    Parameters
    ----------
    pivots : tuple[_TableauPivot, ...]
        Retained pivots of one phase, in order.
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
        One record per snapshot, numbered ``start_iteration + count``, so a capped history
        keeps absolute numbers. The point is ``(design + scaled_lower) * coordinate_scale``.
    """
    return [
        SimplexIteration(
            iteration=start_iteration + pivot.count,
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
        for pivot in pivots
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
    """Return why the candidate fails the primal feasibility check, or None when it passes.

    A bound allowance is ``tolerance * (scale + abs(bound) + abs(x))``. A row allowance is
    ``tolerance * (abs(rhs) + abs(A) @ (abs(x) + scale))``. The tableau works in ``x / scale``, so
    its rounding error in x is proportional to the scale; the scale term accepts that error. A
    finite upper bound, which is also a row ``x <= u``, gets the same allowance in both checks.
    Near the float64 range limit, for example on [-1e308, 1e308], an allowance can round to +inf
    and then accepts its check.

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
