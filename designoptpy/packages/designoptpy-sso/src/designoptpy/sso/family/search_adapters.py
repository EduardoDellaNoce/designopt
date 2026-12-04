# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Connect continuous solvers to product-family searches and verify their proposals.

A bounded family subproblem has a scalar objective, coordinate bounds, inequality residuals
that are feasible at or below zero, and optional equality residuals that are feasible at zero.
Per-group and per-design constraint functions return inequality residuals only. The
complete-family constraint function (``family_constraint_function`` of the cost workflows)
returns an inequality array or an ``(inequality, equality)`` tuple. Negative infinity marks an
inactive inequality and positive infinity rejects a design. NaN is an error.

A numerical solver needs finite values. At the solver boundary, infinite inequality signals
become finite placeholders: -1 for an inactive and +1 for a rejected signal. The cost objective
and the equalities reach the solver unchanged. The placeholders guide the solver but prove
nothing. The default solver is SciPy Sequential Least Squares Programming (SLSQP). SLSQP solves
a sequence of local quadratic approximations with linearized constraints, so it finds a local
minimum, not a certified global one.

After the solve, the workflow verifies two points with the raw values: first the start design,
called the incumbent, then the solver proposal, called the candidate. A point passes when it is
a finite design inside the exact bounds, lies in every required region, meets the linear rows
and the inequality and equality residuals within the feasibility tolerance, and has a finite
recomputed cost. :class:`~designoptpy.sso.family.search_state.SubproblemCheck` gives the order of
the checks and the rejection reasons. The solver's reported cost and convergence report are not
evidence, so the workflow ignores them. The proposal replaces the start only for a strictly
lower recomputed cost; equal costs keep the start. Thus an infeasible low-cost proposal never
replaces a feasible start. Verification does not prove that the solver found a global optimum.

Linear rows ``A @ x <= b`` and ``E @ x = e`` are hard requirements of the returned design. They
reach the solver as residual columns after the raw columns: ``A @ x - b`` after the
inequalities and ``E @ x - e`` after the equalities. Linear rows are exact under the
linearization of SLSQP, so residual columns serve a local solver as well as native linear
constraints. A nonfinite linear residual (an overflowing product) proves nothing about the exact
residual, so it reaches the solver as ``+1``, a violated row, and the check rejects that point.
The rows never certify infeasibility: rows that exclude every checked point give
``design=None`` and ``cost=inf``, a search miss.

Exact observation reuse keeps the value of every design that the solver requested, keyed by the
exact bits of the design, and answers a later request at the same design without a new callback
call. The workflow option ``reuse_observations`` turns it on: the checks then read the cost and
residuals that the solver observed, while the tests themselves, region membership included, run
fresh. Results do not change, and only the callback calls drop, when the callbacks are
deterministic functions of the design. A model that can change between calls, or a callback that
must see every request, needs the option off.

The feasibility tolerance is an absolute allowance, applied once, at verification; the solver
residuals contain none. A local solver such as SLSQP stops on an active constraint within its
own tolerance, often with a small positive residual. A zero allowance therefore rejects many
valid proposals and silently returns the start. The allowance has a scale: for residuals in
large units it is strict, for residuals in tiny units it is loose. Bounds and region membership
have no allowance, so a returned design never lies outside its declared box.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol, cast

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, as_float_array, as_vector
from designoptpy.core.choices import parse_choice
from designoptpy.core.evaluation import finite_solver_residuals
from designoptpy.sso.family.assignments import AssignmentScheme
from designoptpy.sso.family.polyhedral import DEFAULT_FEASIBILITY_TOLERANCE
from designoptpy.sso.family.search_state import (
    CheckSource,
    RejectionReason,
    SubproblemCheck,
    SubproblemEvidence,
    SubproblemResult,
)

type ScalarObjective = Callable[[FloatArray], float]
type InequalityConstraint = Callable[[FloatArray], FloatArray]
type EqualityConstraint = Callable[[FloatArray], FloatArray]
type MembershipCheck = Callable[[FloatArray], bool]
type LinearRows = tuple[FloatArray, FloatArray]
type AssignmentLinearRows = Mapping[AssignmentScheme, tuple[ArrayLike, ArrayLike]]


class BoundedOptimizer(Protocol):
    """Caller-supplied continuous optimizer of a bounded family subproblem.

    Any callable with this call signature qualifies (structural typing).
    :func:`scipy_bounded_optimizer` is the default implementation.
    """

    def __call__(
        self,
        objective: ScalarObjective,
        initial_design: FloatArray,
        lower_bounds: FloatArray,
        upper_bounds: FloatArray,
        constraint: InequalityConstraint | None,
        equality_constraint: EqualityConstraint | None,
        **options: object,
    ) -> SubproblemResult:
        """Minimize ``objective`` subject to the bounds, ``constraint(x) <= 0``, and equalities.

        Parameters
        ----------
        objective : ScalarObjective
            Scalar objective of one design vector.
        initial_design : FloatArray
            Start vector in bound order.
        lower_bounds, upper_bounds : FloatArray
            Bound vectors with the start vector's width.
        constraint : InequalityConstraint | None
            Inequality residual vector, feasible at or below zero, or ``None``.
        equality_constraint : EqualityConstraint | None
            Equality residual vector, feasible at zero, or ``None``.
        **options : object
            Settings of the optimizer (``optimizer_options`` of the workflow).

        Returns
        -------
        SubproblemResult
            Proposed design and solver output. The family workflow verifies the design and
            recomputes its cost.
        """


def scipy_bounded_optimizer(
    objective: ScalarObjective,
    initial_design: FloatArray,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: InequalityConstraint | None,
    equality_constraint: EqualityConstraint | None = None,
    *,
    options: Mapping[str, object] | None = None,
    tolerance: float | None = None,
    jacobian: Callable[[FloatArray], FloatArray] | str | None = None,
) -> SubproblemResult:
    """Minimize a bounded continuous design with SciPy SLSQP; the default :class:`BoundedOptimizer`.

    The function runs the solver and evaluates the objective again at the proposed design. The
    result is a proposal: it can violate constraints even when its cost is finite, and a failed
    solve keeps its design. Family workflows verify it (see the module docstring). Direct callers
    must check bounds, constraints, and ``result.output.success``.

    Parameters
    ----------
    objective : ScalarObjective
        Scalar objective of one design vector.
    initial_design : FloatArray
        Start vector in bound order.
    lower_bounds, upper_bounds : FloatArray
        Equal-length bound vectors.
    constraint : InequalityConstraint | None
        Residual vector, feasible at or below zero, or ``None``. SciPy receives its negation.
    equality_constraint : EqualityConstraint | None, default=None
        Residual vector, feasible at zero, or ``None``.
    options : Mapping[str, object] | None, default=None
        SLSQP controls: ``maxiter`` (positive integer), ``ftol``, ``eps``, ``finite_diff_rel_step``
        (positive finite values), and ``disp`` (Boolean). Unknown settings raise.
    tolerance : float | None, default=None
        Positive finite SciPy stopping tolerance; ``None`` keeps the solver default.
    jacobian : callable | {"2-point", "3-point", "cs"} | None, default=None
        Objective derivative function or derivative estimate; ``None`` keeps the SLSQP default.
        ``"2-point"`` and ``"3-point"`` are finite differences. ``"cs"`` is the complex step, a
        small imaginary perturbation; it requires an objective that accepts complex input.

    Returns
    -------
    SubproblemResult
        Proposed design, its objective value, and the SciPy result as ``output``. A nonfinite
        proposed design gives ``design=None`` and ``cost=inf``.

    Raises
    ------
    TypeError
        ``options`` is not a mapping or None.
    ValueError
        Bounds, start design, or solver controls violate their input rules.
    """
    lower = as_vector(lower_bounds, name="lower_bounds")
    upper = as_vector(upper_bounds, name="upper_bounds", size=lower.size)
    initial = as_vector(initial_design, name="initial_design", size=lower.size)
    if np.any(lower > upper):
        raise ValueError("lower bounds must not exceed upper bounds")
    if options is not None and not isinstance(options, Mapping):
        raise TypeError("options must be a mapping or None")
    settings = dict(options or {})
    supported = {"maxiter", "ftol", "eps", "disp", "finite_diff_rel_step"}
    unknown = set(settings) - supported
    if unknown:
        raise ValueError(f"unsupported SLSQP options: {sorted(unknown)}")
    if "maxiter" in settings and (
        isinstance(settings["maxiter"], bool)
        or not isinstance(settings["maxiter"], (int, np.integer))
        or settings["maxiter"] < 1
    ):
        raise ValueError("maxiter must be a positive integer")
    for name in ("ftol", "eps", "finite_diff_rel_step"):
        if name in settings:
            values = np.asarray(settings[name])
            if (
                values.dtype.kind not in "iuf"
                or not np.all(np.isfinite(values))
                or np.any(values <= 0)
            ):
                raise ValueError(f"{name} must be finite and positive")
    if "disp" in settings and not isinstance(settings["disp"], (bool, np.bool_)):
        raise ValueError("disp must be Boolean")
    if tolerance is not None and (
        isinstance(tolerance, bool) or not np.isfinite(tolerance) or tolerance <= 0
    ):
        raise ValueError("tolerance must be finite and positive or None")
    if jacobian is not None and not callable(jacobian):
        jacobian = parse_choice(jacobian, ("2-point", "3-point", "cs"), name="jacobian")
    scipy_constraints: list[dict[str, object]] = []
    if constraint is not None:

        def scipy_constraint(design: FloatArray) -> FloatArray:
            """Return ``-constraint(design)``; SciPy treats nonnegative values as feasible."""
            return np.asarray(-constraint(design), dtype=np.float64)

        scipy_constraints.append({"type": "ineq", "fun": scipy_constraint})
    if equality_constraint is not None:

        def scipy_equality(design: FloatArray) -> FloatArray:
            """Return ``equality_constraint(design)`` as a float vector."""
            return np.asarray(equality_constraint(design), dtype=np.float64)

        scipy_constraints.append({"type": "eq", "fun": scipy_equality})
    # SciPy loads at the first solve, so importing designoptpy.sso stays light.
    from scipy.optimize import minimize

    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=list(zip(lower, upper, strict=True)),
        constraints=scipy_constraints,
        options=settings,
        tol=tolerance,
        jac=jacobian,
    )
    design = np.asarray(result.x, dtype=np.float64)
    if not np.all(np.isfinite(design)):
        # A failed solver result is a rejection reason, not an evaluation of a NaN design.
        return SubproblemResult(None, np.inf, result)
    cost = float(objective(design))
    return SubproblemResult(design, cost, result)


def _remembered[T](
    function: Callable[[FloatArray], T], limit: int | None = None
) -> Callable[[FloatArray], T]:
    """Return ``function`` with exact observation reuse (see the module docstring).

    The key is the float64 bits of the design. Designs that differ in any bit, also ``0.0`` and
    ``-0.0``, are different keys, so a reused value is always the value of the same design.

    Parameters
    ----------
    function : Callable[[FloatArray], T]
        Function of one finite design vector. It returns a float, an array, or a tuple of
        these.
    limit : int | None, default=None
        Positive maximum number of stored designs; the oldest design is dropped first. ``None``
        sets no limit, so the store lives as long as the wrapper: create it for one solve.

    Returns
    -------
    Callable[[FloatArray], T]
        Function with the same values. A first request returns the value of ``function``
        itself; a stored request returns a copy of the stored value.

    Notes
    -----
    The store keeps its own copy of every array, also inside a tuple. A callback can write each
    result into one output buffer, so a stored reference would change with the next call. A
    stored request returns a new copy, so a caller that changes it in place cannot change the
    store either.
    """
    store: dict[bytes, T] = {}

    def evaluate(design: FloatArray) -> T:
        """Return the stored value of ``design``, or compute and store it."""
        key = np.ascontiguousarray(design, dtype=np.float64).tobytes()
        if key in store:
            return _owned_copy(store[key])
        value = function(design)
        if limit is not None and len(store) >= limit:
            # A dictionary keeps insertion order, so its first key is the oldest design.
            del store[next(iter(store))]
        store[key] = _owned_copy(value)
        return value

    return evaluate


def _owned_copy[T](value: T) -> T:
    """Return ``value`` with a new copy of every array, also inside a tuple; others as given."""
    if isinstance(value, np.ndarray):
        return cast(T, value.copy())
    if isinstance(value, tuple):
        return cast(T, tuple(_owned_copy(item) for item in value))
    return value


def _validate_reuse_observations(value: object) -> bool:
    """Return the ``reuse_observations`` switch; raise TypeError if it is not a ``bool``."""
    if not isinstance(value, bool):
        raise TypeError("reuse_observations must be a boolean")
    return value


def _inequality_values(value: object, name: str) -> FloatArray:
    """Return the flat inequality residuals of a per-group or per-design constraint function.

    An equality belongs to the complete-family constraint, so a tuple is an error that names it.

    Parameters
    ----------
    value : object
        Value returned by the constraint function: a real residual array.
    name : str
        Argument name used in error messages.

    Returns
    -------
    FloatArray
        Flat residual vector without NaN; infinite values are kept.

    Raises
    ------
    TypeError
        If ``value`` is a tuple, for example an ``(inequality, equality)`` pair.
    ValueError
        If a residual is complex or NaN.
    """
    if isinstance(value, tuple):
        raise TypeError(
            f"{name} must return an inequality array; return equality residuals from "
            "family_constraint_function"
        )
    residual = as_float_array(value, name=name).reshape(-1)
    if np.any(np.isnan(residual)):
        raise ValueError(f"{name} must not contain NaN")
    return residual


def _family_constraint_values(value: object) -> tuple[FloatArray, FloatArray]:
    """Return the inequality and equality residuals of a complete-family constraint value.

    Parameters
    ----------
    value : object
        Inequality array, or a tuple ``(inequality, equality)`` of real residual arrays.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Flat inequality and equality residuals without NaN. An array input gives an empty
        equality vector.

    Raises
    ------
    ValueError
        If a tuple has a length other than two, or a residual is complex or NaN.
    """
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError("family constraint tuple must contain inequality and equality values")
        inequality = as_float_array(value[0], name="family constraint inequality").reshape(-1)
        equality = as_float_array(value[1], name="family constraint equality").reshape(-1)
    else:
        inequality = as_float_array(value, name="family_constraint_function").reshape(-1)
        equality = np.empty(0, dtype=np.float64)
    if np.any(np.isnan(inequality)) or np.any(np.isnan(equality)):
        raise ValueError("family_constraint_function must not contain NaN")
    return inequality, equality


def _checked_objective(objective: ScalarObjective) -> ScalarObjective:
    """Return the raw objective with a check of each value that the solver receives.

    The value reaches the solver unchanged, also positive infinity. A placeholder such as
    ``+1`` would tell the solver that a rejected design is cheap whenever real costs exceed
    one.
    """

    def evaluate(design: FloatArray) -> float:
        """Return the raw objective value; ``+inf`` marks an unavailable design.

        Raises
        ------
        ValueError
            If the raw value is not a real scalar, is NaN, or is negative infinity.
        """
        value = as_float_array(objective(design), name="optimizer objective")
        if value.ndim or np.isnan(value):
            raise ValueError("optimizer objective must be scalar and must not contain NaN")
        if np.isneginf(value):
            raise ValueError("optimizer objective must not be negative infinity")
        return float(value)

    return evaluate


def _finite_solver_inequality(
    inequality: InequalityConstraint | None,
) -> InequalityConstraint | None:
    """Return the inequality residuals with finite placeholders for infinite signals, or ``None``.

    :func:`designoptpy.core.evaluation.finite_solver_residuals` replaces ``-inf`` (inactive) by
    ``-1`` and ``+inf`` (rejected) by ``+1``, and keeps the column layout. With unit weights,
    ``+1`` is already a rejection signal, so no extra rejection column is necessary.
    """
    if inequality is None:
        return None

    def evaluate(design: FloatArray) -> FloatArray:
        """Return the finite solver residuals of one design; raise ValueError for NaN."""
        raw = as_float_array(inequality(design), name="optimizer constraint").reshape(-1)
        residuals: FloatArray = finite_solver_residuals(raw[None, :])[0]
        return residuals

    return evaluate


def _linear_rows(value: object, name: str) -> LinearRows | None:
    """Validate one pair of linear rows ``(A, b)`` and return read-only float64 copies.

    The column count is not checked here, because only the search knows the design width.

    Parameters
    ----------
    value : object
        ``None``, or a pair ``(A, b)``: a real matrix ``A`` of shape ``(n_rows, n_columns)`` and
        a real vector ``b`` with one right-hand side per row. Both must be finite.
    name : str
        Argument name used in error messages.

    Returns
    -------
    tuple[FloatArray, FloatArray] | None
        Read-only copies ``(A, b)`` with ``b`` flattened, or ``None`` for ``None``.

    Raises
    ------
    ValueError
        If ``value`` is not a pair, ``A`` is not a matrix with one ``b`` per row, an entry is
        complex, or an entry is not finite.
    """
    if value is None:
        return None
    if not isinstance(value, tuple | list) or len(value) != 2:
        raise ValueError(f"{name} must be (A, b) with one b per row")
    matrix = as_float_array(value[0], name="A")
    vector = as_float_array(value[1], name="b").reshape(-1)
    if matrix.ndim != 2 or matrix.shape[0] != vector.size:
        raise ValueError(f"{name} must be (A, b) with one b per row")
    if not (np.all(np.isfinite(matrix)) and np.all(np.isfinite(vector))):
        raise ValueError(f"{name} must be finite")
    matrix, vector = matrix.copy(), vector.copy()
    matrix.setflags(write=False)
    vector.setflags(write=False)
    return matrix, vector


def _assignment_linear_rows(
    value: object, name: str, *, variant_count: int, width: int | None
) -> dict[AssignmentScheme, LinearRows] | None:
    """Validate the linear rows of a family cost search, given per sharing assignment.

    A packed family design has one block of ``width`` coordinates per group, in group-label
    order, so the rows of an assignment need ``width`` times its number of groups columns. The
    function runs before any solve, so a malformed row set never reaches a cost callback.

    Parameters
    ----------
    value : object
        ``None``, or a mapping from :class:`AssignmentScheme` keys to pairs ``(A, b)``. An entry
        whose value is ``None`` has no rows.
    name : str
        Argument name used in error messages.
    variant_count : int
        Number of product variants; every key must have this width.
    width : int | None
        Number of coordinates of one group block, or ``None`` to skip the column check (a
        family without variants, where no solve can follow).

    Returns
    -------
    dict[AssignmentScheme, tuple[FloatArray, FloatArray]] | None
        Read-only rows per assignment, or ``None`` for ``None``.

    Raises
    ------
    TypeError
        If ``value`` is not a mapping or a key is not an ``AssignmentScheme``.
    ValueError
        If a key width differs from ``variant_count``, a pair is malformed (see
        :func:`_linear_rows`), or a matrix has another column count than the packed design.
    """
    if value is None:
        return None
    if not isinstance(value, Mapping) or not all(
        isinstance(key, AssignmentScheme) for key in value
    ):
        raise TypeError(f"{name} must map AssignmentScheme keys to (A, b) pairs")
    rows: dict[AssignmentScheme, LinearRows] = {}
    for key, pair in value.items():
        if len(key.groups) != variant_count:
            raise ValueError(f"{name} assignments must match the number of product variants")
        checked = _linear_rows(pair, name)
        if checked is None:
            continue
        if width is not None and checked[0].shape[1] != width * key.number_of_groups:
            raise ValueError(
                f"{name} of an assignment must have one column per packed design variable"
            )
        rows[key] = checked
    return rows


def _linear_residuals(design: FloatArray, rows: LinearRows | None) -> FloatArray:
    """Return ``A @ design - b``, one residual per row; an empty vector when ``rows`` is None.

    A finite design can still give a nonfinite residual when a product overflows: the row
    ``[max, -max]`` at ``[2, 1.5]`` gives ``inf - inf = NaN``. Such values are returned without a
    warning, so the caller decides how to treat them.
    """
    if rows is None:
        return np.empty(0, dtype=np.float64)
    matrix, rhs = rows
    with np.errstate(over="ignore", invalid="ignore"):
        residuals: FloatArray = np.asarray(matrix @ design - rhs, dtype=np.float64)
    return residuals


def _linear_check(
    design: FloatArray,
    linear_inequalities: LinearRows | None,
    linear_equalities: LinearRows | None,
    feasibility_tolerance: float,
) -> tuple[RejectionReason | None, FloatArray | None, FloatArray | None]:
    """Check one design against hard linear rows and return the reason and the residuals.

    Every family search applies this one rule, so a design that one step accepts passes every
    later check of the same rows. The residuals carry no placeholder.

    Parameters
    ----------
    design : FloatArray, shape (n_columns,)
        Finite design vector.
    linear_inequalities, linear_equalities : tuple[FloatArray, FloatArray] | None
        Validated rows ``(A, b)`` of ``A @ x <= b`` and ``(E, e)`` of ``E @ x = e``, or ``None``.
    feasibility_tolerance : float
        Absolute allowance of each residual.

    Returns
    -------
    tuple[RejectionReason | None, FloatArray | None, FloatArray | None]
        The first failed reason, in the order ``"nonfinite-linear-residual"``,
        ``"linear-inequality"``, ``"linear-equality"``, or ``None`` when the design passes.
        Then the inequality and the equality residuals, ``None`` for an absent group.
    """
    inequality = (
        None if linear_inequalities is None else _linear_residuals(design, linear_inequalities)
    )
    equality = None if linear_equalities is None else _linear_residuals(design, linear_equalities)
    reason: RejectionReason | None = None
    present = [values for values in (inequality, equality) if values is not None]
    if not all(bool(np.all(np.isfinite(values))) for values in present):
        reason = "nonfinite-linear-residual"
    elif inequality is not None and np.any(inequality > feasibility_tolerance):
        reason = "linear-inequality"
    elif equality is not None and np.any(np.abs(equality) > feasibility_tolerance):
        reason = "linear-equality"
    return reason, inequality, equality


def _with_linear_columns(
    function: Callable[[FloatArray], FloatArray] | None, rows: LinearRows | None
) -> Callable[[FloatArray], FloatArray] | None:
    """Append the linear residual columns of ``rows`` to the solver residuals of ``function``.

    A nonfinite linear column (NaN, ``+inf``, or ``-inf``) becomes ``+1``, a violated row (see
    the module docstring).

    Parameters
    ----------
    function : callable or None
        Solver residual function of one design, or ``None`` for no raw columns.
    rows : tuple[FloatArray, FloatArray] | None
        Validated linear rows, or ``None``.

    Returns
    -------
    callable or None
        ``function`` itself when there are no linear rows; ``None`` when neither part has a
        column; otherwise a function that returns ``[function(x), A @ x - b]``.
    """
    if rows is None or rows[1].size == 0:
        return function

    def evaluate(design: FloatArray) -> FloatArray:
        """Return the raw solver columns, then ``A @ x - b`` with nonfinite entries as ``+1``."""
        values = np.asarray(design, dtype=np.float64)
        linear = _linear_residuals(values, rows)
        linear = np.where(np.isfinite(linear), linear, 1.0)
        if function is None:
            return linear
        raw = as_float_array(function(values), name="optimizer constraint").reshape(-1)
        return np.concatenate((raw, linear))

    return evaluate


def _check_point(
    design: FloatArray | None,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    objective: ScalarObjective,
    inequality: InequalityConstraint | None,
    equality: EqualityConstraint | None,
    membership: MembershipCheck | None,
    feasibility_tolerance: float,
    *,
    linear_inequalities: LinearRows | None = None,
    linear_equalities: LinearRows | None = None,
) -> SubproblemCheck:
    """Apply the verification checks to one point and record the first failure.

    :class:`~designoptpy.sso.family.search_state.SubproblemCheck` gives the order of the checks.
    The objective runs only after every feasibility check passes.

    Parameters
    ----------
    design : FloatArray | None
        Design of the bound width, or ``None`` when the solver proposed no design. A non-finite
        design records ``"invalid-design"``: NaN would otherwise pass both bound comparisons, and
        a solver failure must stay a rejection reason so that the verified start survives.
    lower_bounds, upper_bounds : FloatArray, shape (n,)
        Inclusive bounds without tolerance.
    objective : ScalarObjective
        Raw objective.
    inequality, equality : callable or None
        Raw inequality and equality residual functions, or ``None``.
    membership : MembershipCheck | None
        Authoritative region-membership check without tolerance, or ``None``.
    feasibility_tolerance : float
        Absolute residual allowance.
    linear_inequalities, linear_equalities : tuple[FloatArray, FloatArray] | None, keyword-only
        Validated rows ``(A, b)`` of ``A @ x <= b`` and ``(E, e)`` of ``E @ x = e`` with one
        column per design coordinate, or ``None`` (default).

    Returns
    -------
    SubproblemCheck
        Check record with the first failed check, the computed residuals, and the cost.

    Raises
    ------
    ValueError
        If a residual is NaN or the objective does not return a real scalar.
    """
    if design is None or not np.all(np.isfinite(design)):
        return SubproblemCheck(None, False, "invalid-design")
    if np.any(design < lower_bounds) or np.any(design > upper_bounds):
        return SubproblemCheck(design, False, "bounds")
    linear_reason, linear_inequality, linear_equality = _linear_check(
        design, linear_inequalities, linear_equalities, feasibility_tolerance
    )
    if linear_reason is not None:
        return SubproblemCheck(
            design,
            False,
            linear_reason,
            linear_inequality=linear_inequality,
            linear_equality=linear_equality,
        )
    if membership is not None and not membership(design):
        return SubproblemCheck(
            design,
            False,
            "membership",
            linear_inequality=linear_inequality,
            linear_equality=linear_equality,
        )
    inequality_values = (
        np.empty(0, dtype=np.float64)
        if inequality is None
        else as_float_array(inequality(design), name="constraint").reshape(-1)
    )
    equality_values = (
        np.empty(0, dtype=np.float64)
        if equality is None
        else as_float_array(equality(design), name="equality constraint").reshape(-1)
    )
    if np.any(np.isnan(inequality_values)) or np.any(np.isnan(equality_values)):
        raise ValueError("constraint residuals must not contain NaN")
    reason: RejectionReason | None = None
    if not np.all(np.isfinite(equality_values)):
        reason = "invalid-nonlinear-residual"
    elif np.any(inequality_values > feasibility_tolerance):
        reason = "nonlinear-inequality"
    elif np.any(np.abs(equality_values) > feasibility_tolerance):
        reason = "nonlinear-equality"
    if reason is not None:
        return SubproblemCheck(
            design,
            False,
            reason,
            inequality=inequality_values,
            equality=equality_values,
            linear_inequality=linear_inequality,
            linear_equality=linear_equality,
        )
    value = as_float_array(objective(design), name="objective")
    if value.ndim:
        raise ValueError("objective must return a real scalar")
    if not np.isfinite(value):
        return SubproblemCheck(
            design,
            False,
            "invalid-cost",
            inequality=inequality_values,
            equality=equality_values,
            linear_inequality=linear_inequality,
            linear_equality=linear_equality,
        )
    return SubproblemCheck(
        design,
        True,
        None,
        float(value),
        inequality_values,
        equality_values,
        linear_inequality=linear_inequality,
        linear_equality=linear_equality,
    )


def _solve_bounded_subproblem(
    optimizer: BoundedOptimizer | Callable[..., SubproblemResult],
    optimizer_options: Mapping[str, object] | None,
    objective: ScalarObjective,
    initial_design: FloatArray,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    inequality: InequalityConstraint | None,
    equality: EqualityConstraint | None = None,
    *,
    membership: MembershipCheck | None = None,
    feasibility_tolerance: float = DEFAULT_FEASIBILITY_TOLERANCE,
    reuse_observations: bool = False,
    linear_inequalities: LinearRows | None = None,
    linear_equalities: LinearRows | None = None,
) -> SubproblemResult:
    """Solve one bounded family subproblem and verify the start and the proposal.

    Every family cost subproblem and the common-design score search use this one step; the
    module docstring describes it. The optimizer receives the raw objective, the inequality
    residuals with finite placeholders followed by the linear inequality columns, the raw
    equality residuals followed by the linear equality columns, and the expanded option mapping.
    A custom optimizer therefore receives the linear rows inside its constraint callables.

    Parameters
    ----------
    optimizer : BoundedOptimizer | callable
        Bounded optimizer called as ``optimizer(objective, initial_design, lower_bounds,
        upper_bounds, inequality, equality, **optimizer_options)``.
    optimizer_options : Mapping[str, object] | None
        Keywords passed to ``optimizer``.
    objective : ScalarObjective
        Raw objective. Positive infinity means an unavailable design; NaN raises.
    initial_design : FloatArray, shape (n,)
        Finite start design inside the bounds.
    lower_bounds, upper_bounds : FloatArray, shape (n,)
        Finite ordered bounds.
    inequality : InequalityConstraint | None
        Raw inequality residual function, feasible at or below zero, or ``None``.
    equality : EqualityConstraint | None, default=None
        Raw equality residual function, feasible at zero, or ``None``.
    membership : MembershipCheck | None, keyword-only
        Authoritative region-membership check, or ``None`` when the bounds already decide.
    feasibility_tolerance : float, default=1e-6, keyword-only
        Absolute residual allowance of the verification. Bounds and membership have none.
    reuse_observations : bool, default=False, keyword-only
        Whether the cost, inequality, and equality functions use exact observation reuse within
        this solve. The store ends with the solve.
    linear_inequalities, linear_equalities : tuple[FloatArray, FloatArray] | None, keyword-only
        Validated rows ``(A, b)`` of ``A @ x <= b`` and ``(E, e)`` of ``E @ x = e`` with one
        column per design coordinate, or ``None`` (default).

    Returns
    -------
    SubproblemResult
        The returned design and its recomputed finite cost, or ``design=None`` and
        ``cost=inf`` when neither point passes. ``output`` is the solver output; ``evidence``
        names the returned point and the rejection reason of each other point.

    Raises
    ------
    ValueError
        The optimizer proposes a design with the wrong width, or a residual is NaN.
    """
    if reuse_observations:
        # One memo per function and solve: the checks below read what the solver observed.
        objective = _remembered(objective)
        inequality = None if inequality is None else _remembered(inequality)
        equality = None if equality is None else _remembered(equality)
    configurable_optimizer = cast(Callable[..., SubproblemResult], optimizer)
    proposal = configurable_optimizer(
        _checked_objective(objective),
        initial_design,
        lower_bounds,
        upper_bounds,
        # The linear columns follow the finite placeholders of the raw columns, so a nonfinite
        # linear column cannot reach the NaN check of the raw residuals.
        _with_linear_columns(_finite_solver_inequality(inequality), linear_inequalities),
        _with_linear_columns(equality, linear_equalities),
        **dict(optimizer_options or {}),
    )
    if proposal.design is not None and proposal.design.size != lower_bounds.size:
        raise ValueError("optimizer design width does not match the subproblem")
    checks = [
        _check_point(
            point,
            lower_bounds,
            upper_bounds,
            objective,
            inequality,
            equality,
            membership,
            feasibility_tolerance,
            linear_inequalities=linear_inequalities,
            linear_equalities=linear_equalities,
        )
        for point in (initial_design, proposal.design)
    ]
    incumbent, candidate = checks
    # The incumbent is checked first; the candidate must strictly lower the cost.
    source: CheckSource = "none"
    design: FloatArray | None = None
    cost = np.inf
    for name, check in (("incumbent", incumbent), ("candidate", candidate)):
        if check.accepted and check.cost is not None and check.cost < cost:
            source = "candidate" if name == "candidate" else "incumbent"
            design, cost = check.design, check.cost
    evidence = SubproblemEvidence(source, candidate=candidate, incumbent=incumbent)
    return SubproblemResult(design, cost, proposal.output, evidence)
