# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Decide whether planar and box regions share a design with one linear program (LP).

A planar-trimming region keeps the points of its membership box that satisfy every plane
inequality, and a bounding-box region keeps its box. Both describe membership with linear
inequalities, so the common part of several such regions is a polyhedron: the common bounds cut
by every plane. :func:`polyhedral_intersection` solves one LP for that polyhedron and returns
one of four decisions:

- ``"interior"``: a point with a positive margin to every plane and every box face. The caller
  verifies it like any other witness.
- ``"empty"``: a checked certificate (Farkas multipliers) proves that no design that the regions
  accept exists, also with the rounding allowances of their membership tests.
- ``"undecided"``: neither holds, for example for an intersection of zero volume.
- ``"not-applicable"``: a region is neither a planar nor a bounding-box region, or no coordinate
  is free.

The certificate trusts no solver output: any nonnegative multipliers that pass the check prove
emptiness, so a solver error can only make the decision ``"undecided"``.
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


@dataclass(frozen=True, slots=True, eq=False)
class PolyhedralIntersection(ImmutableArrayRecord):
    """Decision and evidence of the linear-program intersection test.

    Attributes
    ----------
    decision : {"interior", "empty", "undecided", "not-applicable"}
        Outcome of the test (see :func:`polyhedral_intersection`).
    point : FloatArray | None
        Chebyshev center of the polyhedron in design coordinates for ``"interior"``, otherwise
        ``None``. It is not verified yet.
    row_count : int
        Number of linear inequality rows: plane rows of the regions and caller rows.
    solver_status : int | None
        SciPy ``linprog`` status of the LP (0 for an optimum), or ``None`` without an LP.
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
        ``None`` for the other decisions.
    """

    decision: IntersectionDecision
    point: FloatArray | None
    row_count: int
    solver_status: int | None = None
    largest_normalized_residual: float | None = None
    certificate_residual: float | None = None
    core: tuple[int, ...] | None = None


def polyhedral_intersection(
    regions: Sequence[RegionQuery],
    lower: FloatArray,
    upper: FloatArray,
    *,
    physical_inequalities: tuple[FloatArray, FloatArray] | None = None,
) -> PolyhedralIntersection:
    """Find a robust common design of planar and box regions, or prove that none exists.

    The function applies when every region is a :class:`~designoptpy.sso.PlanarRegion` or a
    :class:`~designoptpy.sso.BoundingBoxRegion`. Their memberships are the common bounds
    ``[lower, upper]`` (the intersection of the declared bounds and membership boxes) cut by the
    plane inequalities ``(a - x) @ w <= 0`` of the planar regions. Optional caller rows
    ``A @ x <= b`` describe a physical feasibility constraint from outside: every physically
    feasible design must satisfy them.

    Step 1, the Chebyshev center. In unit-box coordinates ``u = (x - lower) / (upper - lower)``
    of the free coordinates, each row is scaled by its largest absolute coefficient and then by
    its Euclidean norm. The LP minimizes ``s`` subject to every normalized row residual at most
    ``s`` and every box-face distance ``-u_j`` and ``u_j - 1`` at most ``s``. Its solution is the
    center of the largest ball inside the polyhedron (the Chebyshev center), and ``-s`` is the
    ball radius. ``s < 0`` gives ``"interior"`` with that center: it lies at a positive distance
    from every boundary, so rounding cannot move it outside.

    Step 2, the emptiness certificate. Otherwise the function takes the LP multipliers
    ``y >= 0`` of the rows and checks, in design units, Farkas' lemma: for ``g = y @ P`` and
    ``R = y @ q`` of the rows ``P @ x <= q``, every ``x`` in the box satisfies
    ``g @ x >= M = sum_j min(g_j * lower_j, g_j * upper_j)``. ``M > R`` therefore proves that no
    point of the box satisfies all rows. Each plane row is relaxed by the largest rounding
    allowance that its membership test can grant in the box, ``t + 2 * K * eps * L_max`` with
    the region tolerance ``t`` (0 for the automatic allowance), ``K = max(10, d + 2)``, and the
    largest term magnitude ``L_max`` of ``|a - x| @ |w|`` over the box. A design that the region
    accepts therefore satisfies its relaxed row. The check adds the rounding allowance
    ``(n_rows + d + 3) * eps`` times the sum of the magnitudes of all its terms, including the
    terms ``|w| @ |a|`` that define each right-hand side ``-w @ a``, so a rounded check cannot
    certify a feasible system. ``R - M + rounding < 0`` gives ``"empty"``. The LP duality of the
    center problem gives such multipliers whenever ``s > 0``, with the margin ``s`` in unit-box
    coordinates.
    Otherwise the decision is ``"undecided"``.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        Regions in one shared design dimension.
    lower, upper : FloatArray
        Finite ordered common bounds, shape (n_variables,).
    physical_inequalities : tuple[FloatArray, FloatArray] | None, default=None
        Caller rows ``(A, b)`` with ``A`` of shape (n_rows, n_variables) and ``b`` of shape
        (n_rows,), finite. Every physically feasible design must satisfy ``A @ x <= b``.

    Returns
    -------
    PolyhedralIntersection
        Decision, the unverified center for ``"interior"``, and the LP and certificate evidence.

    Raises
    ------
    ValueError
        The caller rows do not match the dimension, or are not finite.

    Notes
    -----
    The Chebyshev center is a robust witness: it is far from every boundary in the unit box.
    A thin overlap with no retained sample, which a local score search can miss, still gives a
    negative ``s`` when it has a positive volume. Regions whose boxes overlap but whose planes
    exclude each other give a positive ``s``, and their multipliers prove emptiness. An
    intersection of zero volume, such as two regions that touch at one plane, gives ``s = 0``
    and is undecided. All arithmetic uses float64, because every region array is float64.
    """
    dimension = lower.size
    rows: list[FloatArray] = []
    # Position of the region that owns each row; caller rows have the owner -1.
    owners: list[int] = []
    rhs: list[float] = []
    allowances: list[float] = []
    # Magnitude of the terms that define each right-hand side, for the rounding allowance.
    definitions: list[float] = []
    epsilon = np.finfo(float).eps
    for position, region in enumerate(regions):
        if isinstance(region, BoundingBoxRegion):
            continue
        if not isinstance(region, PlanarRegion):
            return PolyhedralIntersection("not-applicable", None, 0)
        factor = planar_rounding_factor(dimension)
        tolerance = 0.0 if region.tolerance is None else float(region.tolerance)
        for cut in region.cuts:
            direction = cut.direction
            reach = np.maximum(np.abs(cut.anchor - lower), np.abs(cut.anchor - upper))
            magnitude = float(np.abs(direction) @ reach)
            # Inside means (a - x) @ w <= allowance, that is -w @ x <= -w @ a + allowance.
            rows.append(-direction)
            owners.append(position)
            rhs.append(-float(direction @ cut.anchor))
            allowances.append(tolerance + 2.0 * factor * epsilon * magnitude)
            definitions.append(float(np.abs(direction) @ np.abs(cut.anchor)))
    if physical_inequalities is not None:
        matrix = np.asarray(physical_inequalities[0], dtype=np.float64)
        vector = np.asarray(physical_inequalities[1], dtype=np.float64).reshape(-1)
        if matrix.ndim != 2 or matrix.shape != (vector.size, dimension):
            raise ValueError("physical inequality rows must have shape (n_rows, n_variables)")
        if not (np.all(np.isfinite(matrix)) and np.all(np.isfinite(vector))):
            raise ValueError("physical inequality rows must be finite")
        rows.extend(matrix)
        owners.extend([-1] * vector.size)
        rhs.extend(vector.tolist())
        allowances.extend([0.0] * vector.size)
        definitions.extend(np.abs(vector).tolist())
    count = len(rows)
    free = upper > lower
    if not np.any(free):
        return PolyhedralIntersection("not-applicable", None, count)
    if count == 0:
        # The common bounds alone: their center is interior.
        return PolyhedralIntersection("interior", (lower + upper) / 2.0, 0, None, -0.5)
    raw = np.vstack(rows)
    raw_rhs = np.asarray(rhs)
    relaxed_rhs = raw_rhs + np.asarray(allowances)
    widths = upper - lower

    # Step 1: the Chebyshev center in unit-box coordinates of the free coordinates.
    with np.errstate(over="ignore", invalid="ignore"):
        unit_rows = raw[:, free] * widths[free]
        unit_rhs = raw_rhs - raw @ lower
    if not (np.all(np.isfinite(unit_rows)) and np.all(np.isfinite(unit_rhs))):
        return PolyhedralIntersection("undecided", None, count)
    largest = np.max(np.abs(unit_rows), axis=1)
    scale = np.where(largest > 0.0, largest, 1.0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        norms = np.linalg.norm(unit_rows / scale[:, None], axis=1)
        norms = np.where(norms > 0.0, norms, 1.0)
        normalized = unit_rows / (scale * norms)[:, None]
        normalized_rhs = unit_rhs / (scale * norms)
    # A tiny row coefficient can make the normalized right-hand side overflow. The program then
    # has no float64 form, so the decision is unavailable.
    if not (np.all(np.isfinite(normalized)) and np.all(np.isfinite(normalized_rhs))):
        return PolyhedralIntersection("undecided", None, count)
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
        bounds=[(0.0, 1.0)] * free_count + [(None, None)],
        method="highs",
    )
    status = int(result.status)
    value = float(result.fun) if result.status == 0 else None
    if value is not None and value < 0.0:
        point = lower.copy()
        point[free] = lower[free] + widths[free] * np.clip(result.x[:free_count], 0.0, 1.0)
        point = np.clip(point, lower, upper)
        return PolyhedralIntersection("interior", point, count, status, value)
    if result.status != 0:
        return PolyhedralIntersection("undecided", None, count, status, value)

    # Step 2: check the multipliers of the plane and caller rows as a Farkas certificate.
    multipliers = np.maximum(-np.asarray(result.ineqlin.marginals[:count], dtype=np.float64), 0.0)
    with np.errstate(over="ignore", invalid="ignore"):
        weights = multipliers / (scale * norms)
        combined = weights @ raw
        combined_rhs = float(weights @ relaxed_rhs)
        minimum = float(np.sum(np.minimum(combined * lower, combined * upper)))
        reach = np.maximum(np.abs(lower), np.abs(upper))
        magnitude = float(
            weights @ (np.abs(raw) @ reach + np.asarray(definitions) + np.asarray(allowances))
        ) + float(np.abs(combined) @ reach)
    rounding = (count + dimension + 3) * epsilon * magnitude
    residual = float(combined_rhs - minimum + rounding)
    if not np.isfinite(residual):
        return PolyhedralIntersection("undecided", None, count, status, value)
    if residual >= 0.0:
        return PolyhedralIntersection("undecided", None, count, status, value, residual)
    return PolyhedralIntersection(
        "empty",
        None,
        count,
        status,
        value,
        residual,
        _certificate_core(regions, lower, upper, np.asarray(owners), multipliers, combined),
    )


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
    region that sets each such bound therefore give the same combination. This is the
    infeasible core of the certificate. It is a candidate only: the core has a larger common
    box, so the rounding allowances of its rows grow, and a new test must prove it.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        Planar and bounding-box regions of the test.
    lower, upper : FloatArray, shape (n_variables,)
        Common bounds of the test.
    owners : NDArray[np.int64], shape (n_rows,)
        Position of the region that owns each row; ``-1`` for a caller row.
    multipliers : FloatArray, shape (n_rows,)
        Nonnegative multipliers of the rows.
    combined : FloatArray, shape (n_variables,)
        Combined row ``g`` of the certificate.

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
