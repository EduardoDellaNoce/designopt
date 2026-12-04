# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Decide whether planar and box regions share a design with one linear program (LP).

A planar-trimming region keeps the points of its membership box that satisfy every plane
inequality ``(a - x) @ w <= 0``, and a bounding-box region keeps its box. Both describe
membership with linear inequalities, so the common part of several such regions is a polyhedron:
the common bounds ``[lower, upper]`` (the intersection of the declared bounds and membership
boxes) cut by every plane. Optional caller rows ``A @ x <= b`` and ``E @ x = e`` describe a
physical feasibility constraint from outside: every physically feasible design satisfies them
within ``feasibility_tolerance``. :func:`polyhedral_intersection` solves one LP for that
polyhedron. It finds a robust interior point, proves that the polyhedron is empty, or leaves the
question undecided (see :class:`PolyhedralIntersection`).

Chebyshev center. The LP works in the unit-box coordinates ``u = (x - lower) / (upper - lower)``
of the free coordinates. It scales each row by its largest absolute coefficient and then by its
Euclidean norm. The LP minimizes ``s`` subject to every normalized inequality residual at most
``s``, every box-face distance ``-u_j`` and ``u_j - 1`` at most ``s``, and every normalized
equality row exactly (no ``s`` term). Without equality rows, its solution is the center of the
largest ball inside the polyhedron (the Chebyshev center), and ``-s`` is the ball radius. With
equality rows, the center satisfies them, and ``s`` still measures ambient inequality distances.
The result is in general not the largest ball inside the equality plane. ``s < 0`` puts the
center at a positive distance from every inequality boundary, so rounding cannot move it outside.
The LP point of every optimum is the minimax-residual point: the design whose largest normalized
residual is smallest. An equality row without a free coefficient is constant over the box. An
exactly zero offset ``e - E_row @ lower`` holds everywhere, so the row is dropped. Another offset
leaves the test undecided without an LP, because the row can still hold within
``feasibility_tolerance``.

Emptiness certificate. Farkas' lemma gives a proof of emptiness from nonnegative multipliers
``y`` of the inequality rows ``P @ x <= q`` and multipliers ``z`` of any sign of the equality
rows ``E @ x = e``. For ``g = y @ P + z @ E`` and ``R = y @ (q + delta) + z @ e + |z| @ delta_e``,
every accepted design satisfies ``g @ x <= R``. Every ``x`` in the box satisfies
``g @ x >= M = sum_j min(g_j * lower_j, g_j * upper_j)``. ``M > R`` therefore proves that no
accepted design exists. The test takes the multipliers from the LP and checks this inequality in
design units. The allowances ``delta`` and ``delta_e`` cover what the membership tests accept:

- a plane row: ``t + 2 * K * eps * L_max``, with the region tolerance ``t`` (0 for the
  automatic allowance), ``K = max(10, d + 2)``, and the largest term magnitude ``L_max`` of
  ``|a - x| @ |w|`` over the box;
- a caller inequality row: ``feasibility_tolerance + K * eps * (|A_row| @ reach + |b|)``;
- a caller equality row: ``feasibility_tolerance + K * eps * (|E_row| @ reach + |e|)``,

with ``reach = max(|lower|, |upper|)``. A design that a region accepts, or that meets a caller
row within ``feasibility_tolerance``, therefore satisfies its relaxed row. The check adds the
rounding allowance ``(n_rows + n_equalities + d + 3) * eps`` times the sum of the magnitudes of
all its terms, including the terms ``|w| @ |a|`` that define each plane right-hand side
``-w @ a``. A rounded check therefore cannot certify a feasible system: ``R - M + rounding < 0``
proves emptiness. LP duality of the center problem gives such multipliers whenever ``s > 0``,
with the margin ``s`` in unit-box coordinates. The check trusts no solver output: any
multipliers that pass it prove emptiness, so a solver error can only leave the test undecided.

Limits. The Chebyshev center is a robust witness. A thin overlap of positive volume, which a
local score search can miss, still gives ``s < 0``. Regions whose boxes overlap but whose planes
exclude each other give ``s > 0``, and their multipliers prove emptiness. An intersection of
zero volume, such as two regions that touch at one plane, gives ``s = 0`` and stays undecided;
its minimax-residual point lies on the shared plane. A system that is empty only by a margin
below the allowance of its caller rows stays undecided too, because a design that the physical
check accepts can violate a caller row by up to ``feasibility_tolerance``. All arithmetic uses
float64, because every region array is float64.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.sso.regions import BoundingBoxRegion, PlanarRegion, RegionQuery
from designoptpy.sso.regions._planar_geometry import planar_rounding_factor

type IntersectionDecision = Literal["interior", "empty", "undecided", "not-applicable"]
type LinearProgramStatus = Literal[
    "optimal", "max_iterations", "infeasible", "unbounded", "numerical_error"
]

_LINEAR_PROGRAM_STATUS: dict[int, LinearProgramStatus] = {
    0: "optimal",
    1: "max_iterations",
    2: "infeasible",
    3: "unbounded",
    4: "numerical_error",
}
"""Status name of each SciPy ``linprog`` status integer; any other integer is "numerical_error".

The names are values of :class:`~designoptpy.point.OptimizationStatus`. The evidence stores the
name, because the integer is a detail of one backend.
"""

# This module imports no other family module, so every family module can import the default here.
DEFAULT_FEASIBILITY_TOLERANCE = 1e-6
"""Default absolute allowance of inequality and equality residuals in family verification."""


def _validate_feasibility_tolerance(value: object) -> float:
    """Return the absolute residual allowance of family verification as a float.

    Parameters
    ----------
    value : object
        Candidate tolerance: a finite nonnegative real scalar.

    Returns
    -------
    float
        The tolerance.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or not a real number.
    ValueError
        If ``value`` is negative, NaN, or infinite.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise TypeError("feasibility_tolerance must be a real number")
    tolerance = float(value)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("feasibility_tolerance must be finite and nonnegative")
    return tolerance


@dataclass(frozen=True, slots=True, eq=False)
class PolyhedralIntersection(ImmutableArrayRecord):
    """Decision and evidence of the linear-program intersection test.

    The module docstring defines the Chebyshev center, the minimax-residual point, and the
    emptiness certificate.

    Attributes
    ----------
    decision : {"interior", "empty", "undecided", "not-applicable"}
        Outcome of the test:

        - ``"interior"``: ``point`` has a positive margin to every plane, caller inequality
          row, and box face. The caller still verifies it like any other witness.
        - ``"empty"``: a checked certificate proves that no design exists that the regions
          accept and that meets the caller rows within ``feasibility_tolerance``, also with the
          rounding allowances of the membership tests.
        - ``"undecided"``: neither holds, for example for an intersection of zero volume.
          ``minimax_point`` can still be a common design.
        - ``"not-applicable"``: a region is neither a planar nor a bounding-box region, or no
          coordinate is free.
    point : FloatArray | None
        Chebyshev center of the polyhedron in design coordinates for ``"interior"``, otherwise
        ``None``. It is not verified yet. With caller equality rows, it meets them only up to
        the LP solver tolerance, so a direct caller checks ``|E @ x - e| <= feasibility_tolerance``
        before use.
    row_count : int
        Number of linear inequality rows: plane rows of the regions and caller inequality rows.
    solver_status : LinearProgramStatus | None
        Status name of the LP solve: ``"optimal"``, ``"max_iterations"``, ``"infeasible"``,
        ``"unbounded"``, or ``"numerical_error"``. ``None`` without an LP.
    largest_normalized_residual : float | None
        Optimal value ``s`` of the LP: the largest normalized row residual of the center, in
        unit-box coordinates. Negative for ``"interior"``. ``None`` without an optimum.
    certificate_residual : float | None
        Checked certificate value ``R - M + rounding``; negative proves emptiness. ``None`` when
        no multipliers were checked.
    core : tuple[int, ...] | None
        For ``"empty"``, the positions in ``regions`` of the regions that carry the certificate:
        each region that owns a plane row with a positive multiplier, and a region that sets
        each common bound that the check uses. This is a candidate infeasible core, not a proof:
        the core has a larger common box, so only a new test of the core can prove it empty.
        Caller rows own no region. ``None`` for the other decisions.
    equality_count : int, default=0
        Number of caller equality rows ``E @ x = e`` of the test.
    minimax_point : FloatArray | None, default=None
        Minimax-residual point in design coordinates whenever the LP reports an optimum, for
        every decision. It is clipped to the common bounds, with the fixed coordinates at their
        bound. It equals ``point`` for ``"interior"``. ``None`` without an LP optimum, for
        example for ``"not-applicable"``, an inconsistent equality system, or a program without
        a float64 form. The test does not verify it.
        :func:`~designoptpy.sso.family.find_common_design` checks it as the witness candidate
        of an ``"undecided"`` test.
    """

    decision: IntersectionDecision
    point: FloatArray | None
    row_count: int
    solver_status: LinearProgramStatus | None = None
    largest_normalized_residual: float | None = None
    certificate_residual: float | None = None
    core: tuple[int, ...] | None = None
    equality_count: int = 0
    minimax_point: FloatArray | None = None


def polyhedral_intersection(
    regions: Sequence[RegionQuery],
    lower: FloatArray,
    upper: FloatArray,
    *,
    physical_inequalities: tuple[FloatArray, FloatArray] | None = None,
    physical_equalities: tuple[FloatArray, FloatArray] | None = None,
    feasibility_tolerance: float = DEFAULT_FEASIBILITY_TOLERANCE,
) -> PolyhedralIntersection:
    """Find a robust common design of planar and box regions, or prove that none exists.

    The test applies when every region is a :class:`~designoptpy.sso.PlanarRegion` or a
    :class:`~designoptpy.sso.BoundingBoxRegion`. It solves one LP for the Chebyshev center of
    the common polyhedron. A negative LP value gives ``"interior"``; otherwise the test checks
    the LP multipliers as an emptiness certificate. The module docstring explains both steps
    and their limits.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        Regions in one shared design dimension.
    lower, upper : FloatArray
        Finite ordered common bounds, shape (n_variables,).
    physical_inequalities : tuple[FloatArray, FloatArray] | None, default=None
        Caller rows ``(A, b)`` with ``A`` of shape (n_rows, n_variables) and ``b`` of shape
        (n_rows,), finite. Every physically feasible design satisfies ``A @ x <= b`` within
        ``feasibility_tolerance``.
    physical_equalities : tuple[FloatArray, FloatArray] | None, default=None
        Caller rows ``(E, e)`` with ``E`` of shape (n_equalities, n_variables) and ``e`` of
        shape (n_equalities,), finite. Every physically feasible design satisfies
        ``|E @ x - e| <= feasibility_tolerance``.
    feasibility_tolerance : float, default=1e-6
        Finite nonnegative residual allowance of the caller rows: the allowance of the physical
        check of the family searches.

    Returns
    -------
    PolyhedralIntersection
        Decision, the unverified center for ``"interior"``, the minimax-residual point of every
        LP optimum, and the LP and certificate evidence. With equality rows, the LP can be
        infeasible (for example ``x_0 = 3`` in the box ``[0, 1]``); the decision is then
        ``"undecided"`` without a point.

    Raises
    ------
    TypeError
        ``feasibility_tolerance`` is a Boolean or not a real number.
    ValueError
        The caller rows do not match the dimension or are not finite, or
        ``feasibility_tolerance`` is negative or not finite.
    """
    tolerance = _validate_feasibility_tolerance(feasibility_tolerance)
    dimension = lower.size
    rows: list[FloatArray] = []
    # Position of the region that owns each row; caller rows have the owner -1.
    owners: list[int] = []
    rhs: list[float] = []
    allowances: list[float] = []
    # Magnitude of the terms that define each right-hand side, for the rounding allowance.
    definitions: list[float] = []
    epsilon = np.finfo(float).eps
    factor = planar_rounding_factor(dimension)
    for position, region in enumerate(regions):
        if isinstance(region, BoundingBoxRegion):
            continue
        if not isinstance(region, PlanarRegion):
            return PolyhedralIntersection("not-applicable", None, 0)
        region_tolerance = 0.0 if region.tolerance is None else float(region.tolerance)
        for cut in region.cuts:
            direction = cut.direction
            reach = np.maximum(np.abs(cut.anchor - lower), np.abs(cut.anchor - upper))
            magnitude = float(np.abs(direction) @ reach)
            # Inside means (a - x) @ w <= allowance, that is -w @ x <= -w @ a + allowance.
            rows.append(-direction)
            owners.append(position)
            rhs.append(-float(direction @ cut.anchor))
            allowances.append(region_tolerance + 2.0 * factor * epsilon * magnitude)
            definitions.append(float(np.abs(direction) @ np.abs(cut.anchor)))
    inequality_matrix, inequality_rhs = _caller_rows(physical_inequalities, dimension, "inequality")
    equality_matrix, equality_rhs = _caller_rows(physical_equalities, dimension, "equality")
    # Every coordinate of a design in the box has at most this magnitude, so the rounding error of
    # a caller residual ``A_row @ x - b`` is at most ``K * eps * (|A_row| @ reach + |b|)``.
    box_reach = np.maximum(np.abs(lower), np.abs(upper))
    rows.extend(inequality_matrix)
    owners.extend([-1] * inequality_rhs.size)
    rhs.extend(inequality_rhs.tolist())
    allowances.extend(
        (
            tolerance
            + factor * epsilon * (np.abs(inequality_matrix) @ box_reach + np.abs(inequality_rhs))
        ).tolist()
    )
    definitions.extend(np.abs(inequality_rhs).tolist())
    equality_allowances = tolerance + factor * epsilon * (
        np.abs(equality_matrix) @ box_reach + np.abs(equality_rhs)
    )
    count = len(rows)
    equality_count = int(equality_rhs.size)
    free = upper > lower
    if not np.any(free):
        return PolyhedralIntersection("not-applicable", None, count, equality_count=equality_count)
    if count == 0 and equality_count == 0:
        # The common bounds alone: their center is interior.
        midpoint = (lower + upper) / 2.0
        return PolyhedralIntersection(
            "interior", midpoint, 0, None, -0.5, minimax_point=midpoint.copy()
        )
    raw = np.vstack(rows) if rows else np.empty((0, dimension), dtype=np.float64)
    raw_rhs = np.asarray(rhs, dtype=np.float64)
    relaxed_rhs = raw_rhs + np.asarray(allowances, dtype=np.float64)
    widths = upper - lower

    def undecided(
        status: LinearProgramStatus | None = None,
        value: float | None = None,
        residual: float | None = None,
        minimax: FloatArray | None = None,
    ) -> PolyhedralIntersection:
        """Return an ``"undecided"`` test with the evidence found so far; ``None`` marks none."""
        return PolyhedralIntersection(
            "undecided",
            None,
            count,
            status,
            value,
            residual,
            equality_count=equality_count,
            minimax_point=minimax,
        )

    # Step 1: the Chebyshev center in unit-box coordinates of the free coordinates.
    with np.errstate(over="ignore", invalid="ignore"):
        unit_rows = raw[:, free] * widths[free]
        unit_rhs = raw_rhs - raw @ lower
        unit_equalities = equality_matrix[:, free] * widths[free]
        unit_equality_rhs = equality_rhs - equality_matrix @ lower
    if not all(
        np.all(np.isfinite(values))
        for values in (unit_rows, unit_rhs, unit_equalities, unit_equality_rhs)
    ):
        return undecided()
    # An equality row without a free coefficient is constant over the box. An exactly zero
    # offset holds everywhere, so the row is dropped. Another offset holds nowhere exactly, but a
    # design can meet it within the tolerance, so the test cannot decide.
    constant = np.max(np.abs(unit_equalities), axis=1, initial=0.0) == 0.0
    if np.any(constant & (unit_equality_rhs != 0.0)):
        return undecided()
    kept = np.flatnonzero(~constant)
    normalized, normalized_rhs, divisors = _normalized_rows(unit_rows, unit_rhs)
    equality_normalized, equality_normalized_rhs, equality_divisors = _normalized_rows(
        unit_equalities[kept], unit_equality_rhs[kept]
    )
    # A tiny row coefficient can make the normalized right-hand side overflow. The program then
    # has no float64 form, so the decision is unavailable.
    if not all(
        np.all(np.isfinite(values))
        for values in (normalized, normalized_rhs, equality_normalized, equality_normalized_rhs)
    ):
        return undecided()
    free_count = int(np.count_nonzero(free))
    identity = np.eye(free_count)
    constraint_matrix = np.vstack(
        (
            np.hstack((normalized, -np.ones((count, 1)))),
            np.hstack((-identity, -np.ones((free_count, 1)))),
            np.hstack((identity, -np.ones((free_count, 1)))),
        )
    )
    constraint_rhs = np.concatenate((normalized_rhs, np.zeros(free_count), np.ones(free_count)))
    objective = np.zeros(free_count + 1)
    objective[-1] = 1.0
    # SciPy loads at the first linear program, so importing designoptpy.sso stays light.
    from scipy.optimize import linprog

    result = linprog(
        objective,
        A_ub=constraint_matrix,
        b_ub=constraint_rhs,
        # The equality rows hold exactly; the column of ``s`` is zero.
        A_eq=np.hstack((equality_normalized, np.zeros((kept.size, 1)))) if kept.size else None,
        b_eq=equality_normalized_rhs if kept.size else None,
        bounds=[(0.0, 1.0)] * free_count + [(None, None)],
        method="highs",
    )
    status = _LINEAR_PROGRAM_STATUS.get(int(result.status), "numerical_error")
    if result.status != 0:
        return undecided(status)
    value = float(result.fun)
    minimax = lower.copy()
    minimax[free] = lower[free] + widths[free] * np.clip(result.x[:free_count], 0.0, 1.0)
    minimax = np.clip(minimax, lower, upper)
    if value < 0.0:
        return PolyhedralIntersection(
            "interior",
            minimax,
            count,
            status,
            value,
            equality_count=equality_count,
            minimax_point=minimax.copy(),
        )

    # Step 2: check the multipliers of the inequality and equality rows as a Farkas certificate.
    # HiGHS reports the sensitivity of the optimum to each right-hand side; its negative is the
    # multiplier of the row in ``g = y @ P + z @ E``. The check proves the certificate, so a wrong
    # sign can only fail it.
    multipliers = np.maximum(-np.asarray(result.ineqlin.marginals[:count], dtype=np.float64), 0.0)
    equality_weights = np.zeros(equality_count, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        if kept.size:
            equality_weights[kept] = (
                -np.asarray(result.eqlin.marginals, dtype=np.float64) / equality_divisors
            )
        weights = multipliers / divisors
        combined = weights @ raw + equality_weights @ equality_matrix
        combined_rhs = float(
            weights @ relaxed_rhs
            + equality_weights @ equality_rhs
            + np.abs(equality_weights) @ equality_allowances
        )
        minimum = float(np.sum(np.minimum(combined * lower, combined * upper)))
        inequality_terms = np.abs(raw) @ box_reach + np.asarray(definitions) + allowances
        equality_terms = (
            np.abs(equality_matrix) @ box_reach + np.abs(equality_rhs) + equality_allowances
        )
        magnitude = (
            float(weights @ inequality_terms)
            + float(np.abs(equality_weights) @ equality_terms)
            + float(np.abs(combined) @ box_reach)
        )
    rounding = (count + equality_count + dimension + 3) * epsilon * magnitude
    residual = float(combined_rhs - minimum + rounding)
    if not np.isfinite(residual):
        return undecided(status, value, None, minimax)
    if residual >= 0.0:
        return undecided(status, value, residual, minimax)
    return PolyhedralIntersection(
        "empty",
        None,
        count,
        status,
        value,
        residual,
        _certificate_core(regions, lower, upper, np.asarray(owners), multipliers, combined),
        equality_count=equality_count,
        minimax_point=minimax,
    )


def _caller_rows(
    rows: tuple[FloatArray, FloatArray] | None, dimension: int, kind: str
) -> tuple[FloatArray, FloatArray]:
    """Return validated caller rows ``(matrix, right-hand side)``, or empty rows without them.

    Parameters
    ----------
    rows : tuple[FloatArray, FloatArray] | None
        Caller rows ``(A, b)``: ``A`` of shape (n_rows, n_variables), ``b`` of shape (n_rows,).
    dimension : int
        Number of design variables.
    kind : str
        ``"inequality"`` or ``"equality"``, used in the error messages.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Float64 matrix of shape (n_rows, dimension) and right-hand side of shape (n_rows,); zero
        rows when ``rows`` is ``None``.

    Raises
    ------
    ValueError
        If the matrix shape does not match the dimension and the right-hand side, or an entry is
        not finite.
    """
    if rows is None:
        return np.empty((0, dimension), dtype=np.float64), np.empty(0, dtype=np.float64)
    matrix = np.asarray(rows[0], dtype=np.float64)
    vector = np.asarray(rows[1], dtype=np.float64).reshape(-1)
    if matrix.ndim != 2 or matrix.shape != (vector.size, dimension):
        raise ValueError(f"physical {kind} rows must have shape (n_rows, n_variables)")
    if not (np.all(np.isfinite(matrix)) and np.all(np.isfinite(vector))):
        raise ValueError(f"physical {kind} rows must be finite")
    return matrix, vector


def _normalized_rows(
    unit_rows: FloatArray, unit_rhs: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Scale unit-box rows by their largest absolute coefficient, then by their Euclidean norm.

    After the first scaling, every coefficient lies in ``[-1, 1]`` and the largest one is 1, so
    the norm computation cannot overflow or underflow. A zero row keeps the divisor 1.

    Parameters
    ----------
    unit_rows : FloatArray, shape (n_rows, n_free)
        Row coefficients in unit-box coordinates.
    unit_rhs : FloatArray, shape (n_rows,)
        Right-hand sides in unit-box coordinates.

    Returns
    -------
    tuple[FloatArray, FloatArray, FloatArray]
        Normalized rows, normalized right-hand sides, and the divisor of each row (the largest
        coefficient times the norm). A right-hand side can be infinite when a tiny coefficient
        makes it overflow.
    """
    largest = np.max(np.abs(unit_rows), axis=1, initial=0.0)
    scale = np.where(largest > 0.0, largest, 1.0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        norms = np.linalg.norm(unit_rows / scale[:, None], axis=1)
        norms = np.where(norms > 0.0, norms, 1.0)
        divisors = scale * norms
        return unit_rows / divisors[:, None], unit_rhs / divisors, divisors


def _certificate_core(
    regions: Sequence[RegionQuery],
    lower: FloatArray,
    upper: FloatArray,
    owners: NDArray[np.int64],
    multipliers: FloatArray,
    combined: FloatArray,
) -> tuple[int, ...]:
    """Return the positions of the regions that carry a checked emptiness certificate.

    The certificate combines the rows with a positive multiplier, and it bounds the combined
    row ``g @ x`` from below over the common box with the lower bound of each coordinate where
    ``g_j > 0`` and the upper bound where ``g_j < 0``. The regions that own those rows and one
    region that sets each such bound therefore give the same combination
    (see :attr:`PolyhedralIntersection.core`).

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        Planar and bounding-box regions of the test.
    lower, upper : FloatArray, shape (n_variables,)
        Common bounds of the test.
    owners : NDArray[np.int64], shape (n_rows,)
        Position of the region that owns each inequality row; ``-1`` for a caller row.
    multipliers : FloatArray, shape (n_rows,)
        Nonnegative multipliers of the inequality rows.
    combined : FloatArray, shape (n_variables,)
        Combined row ``g`` of the certificate, including the caller equality rows, which own
        no region.

    Returns
    -------
    tuple[int, ...]
        Sorted region positions; can be empty when only caller rows and bounds that no region
        sets exactly carry the certificate.
    """
    core = set(owners[(multipliers > 0.0) & (owners >= 0)].tolist())
    boxes = []
    for region in regions:
        region_lower, region_upper = region.bounds.lower, region.bounds.upper
        if (box := region.membership_box) is not None:
            region_lower = np.maximum(region_lower, box.lower)
            region_upper = np.minimum(region_upper, box.upper)
        boxes.append((region_lower, region_upper))
    for coordinate in np.flatnonzero(combined != 0.0).tolist():
        side, bound = (0, lower) if combined[coordinate] > 0.0 else (1, upper)
        setters = [
            position
            for position, box in enumerate(boxes)
            if box[side][coordinate] == bound[coordinate]
        ]
        if setters and not core.intersection(setters):
            core.add(setters[0])
    return tuple(sorted(core))


__all__ = ["PolyhedralIntersection", "polyhedral_intersection"]
