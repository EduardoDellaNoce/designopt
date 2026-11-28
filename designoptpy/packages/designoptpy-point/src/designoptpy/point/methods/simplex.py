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

Infeasibility certificate
-------------------------
A positive Phase I objective alone does not prove infeasibility, because the tableau rows are
rounded. For example, the rows x1 + x2 = 2^21, x1 + 2 * x2 = 3 * 2^20, 2 * x1 + 3 * x2 = 5 * 2^20
have the solution [2^20, 2^20], but Phase I can end with a positive objective made of cancellation
noise. INFEASIBLE therefore requires a separating certificate (multipliers whose combination of the
rows contradicts every point of the box) that holds on the supplied rows. The certificate has one
multiplier per supplied row and none per bound, because the proof already minimizes the combined
row over the box. Compensated sums evaluate this combination, because its terms cancel by design.
An uncertain certificate gives NUMERICAL_ERROR. See :func:`_verified_contradiction`. The result
returns every tested candidate with its verdict in ``infeasibility_candidates``, and the verified
one in ``infeasibility_certificate``.

Tradeoff: a coordinate without a bound in the descending direction needs an exact coefficient sign.
Rounded multipliers of general real rows rarely cancel exactly on a free coordinate. A truly
infeasible problem with such rows and a free coordinate in the Phase I basis can therefore give
NUMERICAL_ERROR.

Unboundedness claim
-------------------
A column without a leaving row only proposes a ray, because rounding can remove a blocking
coefficient. UNBOUNDED requires a check on the supplied model: an origin that is feasible within
rounding and an improving recession direction whose row slopes have exact signs. See
:func:`_unbounded_claim_failure`. A failed check gives NUMERICAL_ERROR. A ray in Phase I also gives
NUMERICAL_ERROR, because the sum of artificial variables cannot decrease without limit. An
UNBOUNDED result returns the checked direction in ``unbounded_ray``, in supplied coordinates.

Dual evidence
-------------
An OPTIMAL claim needs a dual certificate (see :func:`_simplex_optimality_message`). The result
returns its internal evidence in ``dual_certificate`` whenever it ran, also when it failed. It
also returns the caller-unit multipliers of the supplied rows, the dual lower bound in caller
objective units, and the duality gap.

Tradeoff: a computed direction rarely has an exact zero slope on a binding row with general real
coefficients. A truly unbounded problem with such a row can therefore give NUMERICAL_ERROR.

SimplexIteration retains the transformed post-pivot tableau, basis, entering column, leaving row,
and phase. Its tableau objective belongs to the transformed phase model; its public objective uses
the caller's model. Dense tableau storage grows with constraint, variable, and completed-pivot
counts. Two retention controls limit it. ``SimplexOptions(retain_tableau=False)`` keeps the
records without their tableaus, and ``history_limit`` keeps only the newest records (``0`` keeps
none). Neither control changes the pivots, the pivot count, or the result. The separate
solve_linear_program adapter uses HiGHS and exposes no internal pivot history.

A tableau is a coefficient table for constraints and the current objective.
Slack is unused inequality allowance; surplus measures excess in a reversed inequality.
Artificial variables temporarily provide a starting basis.
Degeneracy permits a basis change with no design movement.
A reduced cost is the objective-change coefficient of a nonbasic variable.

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

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections import deque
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
from designoptpy.point.program_models import LinearProgram, typed_program_to_problem
from designoptpy.point.results import (
    EvaluationCounts,
    InfeasibilityCandidate,
    InfeasibilityCertificate,
    IterationRecord,
    LinearProgrammingResult,
    OptimizationStatus,
    SimplexDualCertificate,
)


@dataclass(frozen=True, slots=True, eq=False)
class SimplexOptions(ImmutableArrayRecord):
    """Configure the Python dense two-phase simplex method.

    The defaults are 100 total pivots, tolerance=1e-10, the Dantzig pivot rule, and one retained
    record with its tableau for every pivot. The solver allows zero pivots; all phases and
    artificial-basis cleanup share the supplied budget. It applies relative scaled feasibility
    and dual-certificate checks. It pivots only on material reduced costs.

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
    retain_tableau : bool
        Whether each retained :class:`SimplexIteration` holds its full post-pivot tableau,
        default True. One tableau holds about ``rows * columns`` numbers. False keeps the records
        with ``tableau=None``.
    history_limit : int | None
        ``None`` (default) keeps every record. A nonnegative integer keeps only the newest
        records, with their absolute iteration numbers. Zero keeps no record: ``history`` is
        empty. The solver builds no snapshot for a record that it does not keep.

    Neither retention control changes the pivots, ``n_iterations``, the pivot budget, the phase
    statuses, or the result. ``n_iterations`` still counts every completed pivot.
    """

    max_iterations: int = 100
    tolerance: float = 1e-10
    pivot_rule: Literal["dantzig", "bland"] = "dantzig"
    retain_tableau: bool = True
    history_limit: int | None = None

    def __post_init__(self) -> None:
        """Validate the pivot budget, the certificate tolerance, the pivot rule, and retention.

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
            If the pivot budget or ``history_limit`` is not an integer, the pivot rule is not a
            string, or ``retain_tableau`` is not a boolean.
        ValueError
            If the pivot budget, certificate tolerance, or pivot rule is invalid, or
            ``history_limit`` is negative.
        """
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
    tableau : FloatArray | None
        Tableau after the Gauss--Jordan pivot, including the objective row and right-hand side.
        None when ``SimplexOptions.retain_tableau`` is False.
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

    tableau: FloatArray | None
    phase: int
    entering_variable: int
    leaving_row: int
    basis: IntArray
    tableau_objective: float


@dataclass(frozen=True, slots=True)
class _CallerModel:
    """Store the supplied model that decides an infeasibility or unboundedness claim.

    A split problem has separate nonnegative parts for one free coordinate. A claim must hold on the
    supplied coordinate, so the split solve keeps this record of the supplied problem.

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
    """Store one internal post-pivot tableau and basis snapshot.

    The record copies the transformed design, objective, entering column, and leaving row.
    The public history conversion later maps these coordinates to the caller's
    model. ``count`` is the number of pivots of its phase up to and including this pivot, so a
    capped history keeps the absolute iteration numbers. ``tableau`` is None when the tableau is
    not retained.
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
    """Store the endpoint and completed pivots from one simplex phase.

    The record holds the final tableau, explicit basis, status, and diagnostic message together.
    The outer solver uses ``pivot_count`` to enforce the shared phase budget. ``pivots`` holds the
    snapshots of the newest completed pivots that ``SimplexOptions.history_limit`` keeps (every
    pivot without a limit, none for a zero limit). ``ray`` is
    the proposed tableau direction of an UNBOUNDED end, with one entry per tableau column, and
    None otherwise.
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
) -> LinearProgrammingResult:
    """Solve a linear program (LP) and retain its Python dense tableau pivots.

    The function normalizes affine (linear terms plus a constant) coefficients and optional
    constraints before the two-phase solve. Empty lower bounds mean zero; empty upper bounds mean
    positive infinity. A lower bound of -inf makes its coordinate free: the solver splits it into
    two nonnegative parts (see the module Free coordinates section). The function uses the
    supplied SimplexOptions or its defaults. It returns original-coordinate designs and
    objectives with separate phase and termination evidence. Artificial variables construct
    feasibility before optimization of the original objective. Each completed Gauss--Jordan pivot
    is retained as a SimplexIteration, within ``options.history_limit``. Its tableau is retained
    unless ``options.retain_tableau`` is False.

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
        phase II, the relative scaled-tableau optimality/feasibility tolerance, the pivot
        rule, and the retention controls ``retain_tableau`` and ``history_limit``.

    Returns
    -------
    LinearProgrammingResult
        Returned design/objective, slack values, phase summaries, termination
        data, and the Python pivot history that the retention controls keep (the newest
        ``history_limit`` records, with ``tableau=None`` when ``retain_tableau`` is False;
        ``n_iterations`` still counts every pivot). ``slack_values`` uses the layout of
        :func:`solve_linear_program`: ``b - A @ x`` for each inequality row, then ``x - lower``
        and ``upper - x`` for each variable. An infinite bound gives an infinite entry.
        ``phase_one_status`` is None when no artificial variables are needed, and
        ``phase_two_status`` is None when Phase I or the artificial-basis cleanup does not end
        at a feasible basis. With free coordinates, every point is mapped back to the caller's
        coordinates, while each pivot tableau and basis belongs to the split problem.
        ``feasible`` is the final primal feasibility check of the candidate whenever Phase II ran
        (also at ``MAX_ITERATIONS``, ``UNBOUNDED``, and a failed certificate), and None when
        Phase I or the artificial-basis cleanup stopped first.
        ``INFEASIBLE`` requires a separating certificate that holds on the supplied rows. A positive
        Phase I objective without such a certificate gives ``NUMERICAL_ERROR``, because it can be
        cancellation noise on a feasible problem (see the module Infeasibility certificate section).
        ``UNBOUNDED`` requires a checked origin and recession direction on the supplied model. A
        failed check gives ``NUMERICAL_ERROR`` (see the module Unboundedness claim section).
        The evidence of these decisions follows these presence rules:

        - ``dual_certificate``: whenever the dual certificate ran, also when it failed.
        - ``inequality_multipliers`` and ``equality_multipliers``: when the dual certificate
          ran and its multipliers are finite, in caller units of the supplied rows. A family
          whose caller-unit value leaves the float64 range is None.
        - ``dual_lower_bound`` and ``duality_gap``: when the dual certificate ran and its dual
          objective is finite.
        - ``unbounded_ray``: only for ``UNBOUNDED``.
        - ``infeasibility_certificate``: only for ``INFEASIBLE``.
        - ``infeasibility_candidates``: when Phase I ended at an optimum with a positive sum of
          artificial variables; empty otherwise.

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
        The multipliers, candidates, and certificate refer to the supplied rows, and the ray
        to the supplied coordinates. ``dual_certificate`` belongs to the split tableau.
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
    caller : _CallerModel | None
        Supplied problem of a split solve, which decides an infeasibility or unboundedness claim.
        None means that this model is the supplied problem.

    Returns
    -------
    LinearProgrammingResult
        Candidate in caller coordinates, objective, status, phase statuses, slack, and every
        completed pivot. Success requires OPTIMAL after the feasibility and dual checks.
        ``feasible`` holds the primal check after every Phase II end, else None. A positive
        Phase I objective gives INFEASIBLE only with a verified certificate, else NUMERICAL_ERROR.
        A Phase II ray gives UNBOUNDED only after its check on the supplied model, else
        NUMERICAL_ERROR. A Phase I ray gives NUMERICAL_ERROR.

    Raises
    ------
    ValueError
        Coordinate scaling of the rows or the objective leaves the float64 range.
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

    if artificial_count:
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
                    tableau = _pivot_tableau(tableau, row, entering)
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
        cost = np.zeros(tableau.shape[1] - 1)
        transformed_linear = linear * coordinate_scale
        if not np.all(np.isfinite(transformed_linear)):
            raise ValueError("simplex objective scaling exceeds finite precision.")
        objective_scale = float(np.max(np.abs(transformed_linear))) or 1.0
        objective_unit = 1.0 / objective_scale
        cost[:dimension] = transformed_linear / objective_scale
        tableau = _canonical_tableau(tableau, cost, basis)
        phase_two_controls = replace(options, max_iterations=options.max_iterations - pivot_count)
        phase_two = _solve_tableau(tableau, basis, phase_two_controls, objective_unit)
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
                failure, dual_certificate = _simplex_optimality_message(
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
        objective_value=objective_value,
        status=status,
        success=status is OptimizationStatus.OPTIMAL,
        message=message,
        n_iterations=pivot_count,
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
        inequality_multipliers=inequality_multipliers,
        equality_multipliers=equality_multipliers,
        dual_lower_bound=dual_lower_bound,
        duality_gap=None if dual_lower_bound is None else objective_value - dual_lower_bound,
        dual_certificate=dual_certificate,
        unbounded_ray=unbounded_ray,
        infeasibility_certificate=infeasibility_certificate,
        infeasibility_candidates=infeasibility_candidates,
    )


def _compensated_products(matrix: FloatArray, vector: FloatArray) -> FloatArray:
    """Return ``matrix @ vector``, computed as if in twice the working precision (the Dot2 method).

    The function adds one column product at a time to every row sum. Veltkamp splitting and the
    Dekker product recover the rounding remainder of each product, and an error-free addition
    recovers the remainder of each sum. The remainders are added separately at the end, so a small
    term survives the cancellation of large terms. Zero entries of ``vector`` add nothing, so an
    all-zero vector returns exact zeros.

    The domain is finite real input. Splitting overflows for a magnitude near 1e300. The function
    then omits the remainder of that product, which keeps its ordinary rounding, and still adds the
    remainder of the sum. A sum beyond the float64 range gives a nonfinite entry.

    Parameters
    ----------
    matrix : FloatArray
        Coefficients, shape (n_rows, n_columns). n_rows can be zero.
    vector : FloatArray
        Multiplied values, shape (n_columns,).

    Returns
    -------
    FloatArray
        Accurate products, shape (n_rows,).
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
    """Solve ``B.T @ dual = cost[basis]`` for the basic columns B, without the pivoted tableau.

    The function uses the minimum-norm least-squares solution, because redundant rows leave the
    multipliers nonunique. Three refinement steps reduce the linear residual. The solve does not
    inherit the rounding that the tableau accumulates over its pivots.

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
    of its size estimate. For example, ``2^-1000 * 2^-75`` rounds to zero, so its sum and its size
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

    Rational arithmetic evaluates the sum without rounding. Rational arithmetic itself has no
    unsafe product, but the float64 sums that use this sign do, so the function rejects one
    (:func:`_has_unsafe_product`).

    The domain is finite real input of one common length.

    Parameters
    ----------
    left, right : FloatArray
        Factors of the products, shape (n_terms,).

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

    The function divides all multipliers by the smallest significant magnitude. It rounds each
    ratio to a multiple of ``2^-20`` and clears a magnitude below ``2^-30`` of the largest one.
    Integer rows often have small rational multipliers. For example, the noisy multipliers
    ``[1 + 2^-52, 1, -1]`` become ``[1, 1, -1]``, which cancel exactly on a free coordinate. The
    result is only a candidate: :func:`_verified_contradiction` still decides.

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
    """Express the Phase I dual as separating certificates in supplied units, and verify them.

    The Phase I multipliers ``dual`` satisfy ``dual @ column <= 0`` for each real column and
    ``dual @ rhs > 0`` at a positive Phase I optimum. Together with nonnegative real variables, this
    contradicts ``coefficients @ z == rhs``. The multiplier of supplied row i is
    ``-dual_i * sign_i / scale_i``, because the tableau flipped and scaled that row. The scaled rows
    are rounded, so these values alone prove nothing; :func:`_verified_contradiction` decides.

    The upper-bound rows of the tableau give no multipliers. The verifier minimizes the combined row
    over the supplied box, so a bound added to that row cannot raise its minimum.

    A basic slack column has zero cost and one nonzero row entry, so the multiplier of its row is
    exactly zero. The function sets this zero, so rounding cannot put a false term on that row.

    The verifier needs an exact coefficient sign on each coordinate without a bound in the
    descending direction. A basic column has a zero reduced cost, so rounding alone would set that
    sign. The function therefore tries two candidates that do not depend on that rounding:

    1. Short multipliers (:func:`_short_multipliers`). They cancel exactly when the true
       multipliers are small rational numbers. A free coordinate has no other way to pass.
    2. Multipliers with a small positive coefficient margin on every coordinate that has only a
       lower bound. The solve targets a reduced cost equal to the margin on such a basic column.
       The coefficient then points to the finite lower bound beyond the rounding of the solve.

    Each candidate proves infeasibility only through the verifier, so its construction needs no
    proof. A margin can use up a very small separation; the result is then NUMERICAL_ERROR.

    The function builds and verifies the candidates in this order and lists each one that it
    built, zero to two entries:

    - A candidate whose dual is not finite is not listed, and the loop stops.
    - A candidate with a finite dual is listed with the multipliers that the verifier tests: the
      short-grid form for the plain candidate, the unrounded form for the margin candidate.
    - A listed candidate whose separation ``rhs @ dual`` is not above the tolerance gets no
      verdict (``contradiction`` and ``stationarity_residual`` are None), and the loop stops.
    - The loop stops after the first verified candidate.

    So infeasibility is proven exactly when the last listed candidate has a contradiction.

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
        Listed candidates in loop order, each with its verdict.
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

    The combination of the rows gives ``g @ x <= R`` for every feasible x. Thus
    ``min(g @ x) > R`` over the box is a contradiction. Compensated sums evaluate g and R, because
    their terms cancel by design.

    The bounds enter only through this minimum. Adding the bound row ``x_j <= u_j`` with a
    multiplier ``v >= 0`` subtracts ``v * (u_j - x_j) >= 0`` from the contradiction at each box
    point, so bound multipliers cannot strengthen the proof.

    The exact sign of each ``g_j`` selects its descending direction. A term ``g_j * x_j`` has the
    minimum ``g_j * endpoint`` when the box has a finite endpoint in that direction. A nonzero
    ``g_j`` without such an endpoint has no minimum, so the proof fails. A small remainder is not
    harmless here: the rows ``8 * x1 + (8 + 2^-49) * x2 = 8``, ``5 * x1 + (5 + 2^-50) * x2 = 4``
    admit the distant point [-2^52, 2^52] exactly, although rounded multipliers suggest a
    contradiction.

    Each minimum term has the coefficient-evaluation error ``8 * (rows + 1) * eps *
    sum(abs(terms)) * abs(endpoint)``. The contradiction ``min(g @ x) - R`` must exceed these errors
    and the same relative bound on R and on the minimum terms.

    An unsafe product in any sum rejects the proof (:func:`_has_unsafe_product`). The rows
    ``2^-1000 * x = 2^-500``, ``x = 2^500`` are feasible, but the multiplier ``-2^-75`` has a
    coefficient that underflows to zero and leaves only ``R = -2^-575``.

    The function also returns the stationarity residual, a diagnostic that does not change the
    verdict. It is the largest ``|g_j| / term_size_j`` over the coordinates without a finite bound
    in the descending direction of the rounded ``g_j``, with ``term_size_j = sum_i |A_ij| |y_i|``.
    Such a coordinate must cancel exactly for a proof. Zero means that no such coordinate
    exists; a positive value shows how far the multipliers were from cancelling there.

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
        Nonnegative residual of the coordinates without a descending endpoint. None when an
        unsafe product stopped the verifier, or when R, a coefficient ``g_j``, or a term size is
        not finite.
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

    The claim needs an origin and a direction. The origin must meet each row and bound within
    rounding. The direction must have ``A @ d <= 0``, ``E @ d == 0``, ``d_j >= 0`` on a finite lower
    bound, ``d_j <= 0`` on a finite upper bound, and a strictly negative objective slope. Then
    ``point + t * d`` stays feasible for every ``t >= 0``, and the objective has no lower limit.

    The origin and the objective slope use the cancellation error bound
    ``8 * (n_variables + 2) * eps * sum(abs(terms))``. An origin passes within this bound, because
    its exact residual cannot be told apart from zero. The bound is relative to the terms, so the
    rows ``x1 = 0``, ``x1 = 1e-14`` fail at the origin ``x1 = 0``. A true problem with
    ``3 * x1 = 1`` passes at the rounded origin. The objective slope must lie below minus its bound,
    because a zero slope gives no descent. Thus ``c = [2, -1, 1]``,
    ``A = [[-2, 0, 1], [-2, 3, -5]]``, ``b = 0``, ``x >= 0``, with ``d = [1, 4, 2]``, fails:
    rounding removed a blocking coefficient, and its slope is exactly zero.

    The row slopes ``A @ d`` and ``E @ d`` use exact signs (:func:`_exact_dot_sign`). A wrong or
    unavailable sign fails the claim. A ray goes to any distance, so a rounding-level slope grows
    without limit. The free problem ``c = [-1, 0]``, ``E = [[1, 1 + 2^-52], [1, 1]]``, ``d = 0``
    forces ``x = 0``, although a computed direction near ``[1, -1]`` has only a rounding-level
    slope.

    Tradeoff: a computed direction rarely has an exact zero slope on a binding row with general
    real coefficients, so a truly unbounded problem with such a row can give NUMERICAL_ERROR.

    Limit: the origin check stays relative, because an origin stays at one point and the solver
    defines feasible by a relative tolerance. A ray from a rounded origin can therefore pass on rows
    that are inconsistent only at a rounding level. ``c = [0, -1]``, ``E = [[3, 0], [3, 0]]``,
    ``d = [1, 1 + 2^-51]`` reports UNBOUNDED, although no exact point meets both rows.

    An unsafe product (:func:`_has_unsafe_product`) or a nonfinite value fails the claim. This
    includes an origin residual or a sum of absolute products beyond the float64 range, because an
    infinite error bound accepts any residual.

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
    # Flip each equality row whose coefficients are all nonpositive.
    flip = np.all(equalities <= 0.0, axis=1)
    rows = np.vstack((inequalities, np.where(flip[:, None], -equalities, equalities)))
    rhs = np.concatenate((inequality_rhs, np.where(flip, -equality_rhs, equality_rhs)))
    # Keep the rows with a >= 0 and b >= 0; ``~(rhs < 0)`` keeps a NaN right side, as before.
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
) -> tuple[str | None, SimplexDualCertificate]:
    """Return a dual-certificate failure message (None when the gap passes) and its evidence.

    The function recovers dual multipliers from the explicit basis and refines their linear
    residuals. It corrects inequality multiplier signs and bounds residual gains using finite
    coordinate limits. It rejects NaN or infinite evidence or an unresolved gain on an unbounded
    coordinate. It compares the primal and dual objectives with the configured relative
    tolerance.

    The function returns this evidence as a :class:`SimplexDualCertificate` also when the
    check fails.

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
    message : str | None
        Failure message, or None when the dual lower bound certifies the candidate value.
    certificate : SimplexDualCertificate
        The sign-corrected multipliers, residual costs, and coordinate limits. The primal and
        dual objectives and the gap are None when nonfinite evidence or an unbounded descent
        term stops the check before the gap.
    """
    dual = _basis_dual(coefficients, basis, cost)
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
    # Gauss--Jordan elimination of the entering column from all other rows at once: each row r
    # loses result[r, entering] times the normalized pivot row. This is one rank-one update with
    # the same product and subtraction per entry as a loop over the rows.
    others = np.arange(result.shape[0]) != leaving
    result[others] -= np.outer(result[others, entering], result[leaving])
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
    tableau: FloatArray,
    basis: IntArray,
    dimension: int,
    entering: int,
    leaving: int,
    count: int,
    retain_tableau: bool,
) -> _TableauPivot:
    """Store one completed pivot in an internal history record.

    The function retains the full tableau (when ``retain_tableau``) and a copy of the basis with
    the first dimension transformed design coordinates. It records entering/leaving indices, the
    phase pivot count, and the transformed tableau objective for later public conversion. The
    record shares the tableau array without a copy: :func:`_pivot_tableau` returns a new array
    for every pivot, and no later step writes into a tableau in place. The basis is copied,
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
    """Remove the oldest pivot records beyond the newest-record cap, in place.

    Parameters
    ----------
    history : list[SimplexIteration]
        Retained pivot records in iteration order.
    limit : int | None
        Nonnegative record cap, or None for no cap. Zero removes every record.

    Returns
    -------
    None
        The function changes ``history`` in place and keeps the iteration numbers of the
        remaining records.
    """
    if limit is not None and len(history) > limit:
        del history[: len(history) - limit]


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
    candidates = np.flatnonzero(nonbasic & (costs > 0.0) & ~improving)
    if candidates.size:
        # One ratio test for all small positive costs: the largest step of a column is the
        # smallest max(rhs, 0) / coefficient over its positive coefficients, and infinity
        # when no row blocks it.
        coefficients = tableau[: basis.size, candidates]
        positive = coefficients > 0.0
        steps = np.full(coefficients.shape, np.inf)
        rhs = np.broadcast_to(np.maximum(tableau[: basis.size, -1], 0.0)[:, None], steps.shape)
        np.divide(rhs, coefficients, out=steps, where=positive)
        maximum_step = np.min(steps, axis=0, initial=np.inf)
        improving[candidates] = ~np.isfinite(maximum_step) | (
            costs[candidates] * maximum_step > gain_tolerance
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
        Pivot budget of this phase, the relative materiality and ratio-tie tolerance, the
        pivot rule, and the retention controls ``retain_tableau`` and ``history_limit``.
    objective_unit : float
        Tableau value of one objective unit for the materiality gain floor; see
        :func:`_improving_columns`.

    Returns
    -------
    _TableauSolve
        Final tableau, the snapshots of the newest completed pivots (at most
        ``options.history_limit``; none for a zero limit), the completed-pivot count, status
        (OPTIMAL, MAX_ITERATIONS, UNBOUNDED, or NUMERICAL_ERROR), message, basis, and the
        proposed ray of an UNBOUNDED end. The caller verifies this ray.
    """
    current = tableau.copy()
    current_basis = basis.copy()
    # A bounded deque drops the oldest snapshot, so the phase holds at most the cap at any time.
    pivots: deque[_TableauPivot] = deque(maxlen=options.history_limit)
    pivot_count = 0
    # Design-variable columns precede slack and artificial-variable columns.
    # Retain all columns in snapshots. Select design columns for the public result.
    while True:
        improving = _improving_columns(current, current_basis, options.tolerance, objective_unit)
        if not improving.size:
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
    """Map completed internal pivots to public simplex iteration records.

    The function applies ``(design + scaled_lower) * coordinate_scale`` to each transformed
    design. It evaluates its original linear objective, and retains the phase tableau (or None)
    and pivot indices. Each iteration number is the phase pivot count of the snapshot offset by
    the pivots completed in earlier phases, so a capped history keeps absolute numbers.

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
        One record per retained pivot, numbered ``start_iteration + count``.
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
