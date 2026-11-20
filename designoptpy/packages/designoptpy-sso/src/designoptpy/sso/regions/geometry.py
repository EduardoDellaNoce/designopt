# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare candidate geometry in normalized coordinates.

Coordinates are normalized to their declared design domains. Convex comparisons use boundary
vertices and bounded optimization.
Corner comparisons use exposed rectangular faces or partition cells.
Work limits prevent unbounded geometry enumeration. Unsupported comparisons raise an error instead
of certifying a result. :func:`describe_geometry` returns the normalized description that the
comparisons use, so a caller can inspect and keep it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.validation import validate_integer

from ..geometry_policy import GeometryEvidence as GeometryEvidence
from ..geometry_policy import GeometryUnavailableError as GeometryUnavailableError
from ..geometry_policy import GeometryWorkPolicy as GeometryWorkPolicy
from .base import CandidateRegion, GeometryComparable, _inside_labels
from .bounding_box import BoundingBoxRegion
from .convex_hull import ConvexHullRegion
from .corner import CornerRemovalRegion, _corner_partition_axes
from .planar import PlanarRegion

_DEFAULT_GEOMETRY_WORK = GeometryWorkPolicy()


def validate_geometry_comparable(region: CandidateRegion) -> None:
    """Require built-in geometry or the complete bounded comparison capability.

    Parameters
    ----------
    region : CandidateRegion
        Candidate produced by a component factory.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    TypeError
        A custom region lacks a change or containment hook.

    Notes
    -----
    This check verifies the callable interface. Each subsequent comparison validates its result.
    The interface check alone does not prove a custom region's mathematical claims.
    """
    if not isinstance(
        region, (BoundingBoxRegion, ConvexHullRegion, CornerRemovalRegion, PlanarRegion)
    ) and not isinstance(region, GeometryComparable):
        raise TypeError("candidate region requires GeometryComparable capability")


def _work_policy(policy: GeometryWorkPolicy, maximum_cells: int | None) -> GeometryWorkPolicy:
    """Resolve the shared geometry policy or an explicit single-operation cap.

    Parameters
    ----------
    policy : GeometryWorkPolicy
        Shared geometry work policy.
    maximum_cells : int | None
        Positive cell cap of this one operation, or ``None`` to keep the policy cap.

    Returns
    -------
    GeometryWorkPolicy
        ``policy``, or a copy with ``maximum_cells`` replaced.

    Raises
    ------
    TypeError
        If ``policy`` is not a ``GeometryWorkPolicy`` or ``maximum_cells`` is not an integer.
    ValueError
        If ``maximum_cells`` is below one.
    """
    if not isinstance(policy, GeometryWorkPolicy):
        raise TypeError("policy must be GeometryWorkPolicy")
    return (
        policy
        if maximum_cells is None
        else replace(
            policy, maximum_cells=validate_integer(maximum_cells, "maximum_cells", minimum=1)
        )
    )


def _sorted_rows(values: FloatArray, precision_digits: int) -> FloatArray:
    """Return unique rows in canonical lexicographic coordinate order.

    Each coordinate is first rounded to ``precision_digits`` decimal places, so rows that differ
    only by rounding error usually become one row. Two values on opposite sides of a rounding
    boundary still differ after rounding.

    Parameters
    ----------
    values : FloatArray, shape (n_rows, n_columns)
        Finite rows.
    precision_digits : int
        Decimal places of the rounding, ``GeometryWorkPolicy.precision_digits``.

    Returns
    -------
    FloatArray, shape (n_unique, n_columns)
        Rounded unique rows in increasing lexicographic order.
    """
    return np.unique(np.round(values, precision_digits), axis=0)


def _box_description(region: CandidateRegion) -> Box | None:
    """Return the box that a box-kind region is exactly, or ``None`` for other geometry.

    Three built-in regions classify by one box alone:

    - a bounding-box region (its box, or the domain without one);
    - an unfitted convex hull (its pending box, or the domain when it is uninitialized);
    - a planar region without cuts (its envelope).

    Parameters
    ----------
    region : CandidateRegion
        Candidate whose comparison description is requested.

    Returns
    -------
    Box | None
        The membership box in physical coordinates, or ``None`` when the region is not
        box-kind.

    Notes
    -----
    A box comparison needs no vertex enumeration and no linear program. Box-kind regions
    therefore compare and prove containment by their endpoints, whatever their class, and a
    box enters a comparison with convex geometry as its corners.
    """
    if isinstance(region, BoundingBoxRegion):
        return region.box or region.bounds
    if isinstance(region, ConvexHullRegion) and region.vertices is None:
        return region.sampling_box
    if isinstance(region, PlanarRegion) and not region.cuts:
        return region.sampling_box
    return None


def _grid_rows(axes: tuple[np.ndarray, ...]) -> np.ndarray:
    """Return every combination of one value per axis, one combination per row.

    Rows follow ``itertools.product`` order: the last axis changes fastest.
    The result has shape ``(prod(axis sizes), len(axes))`` and the dtype of the axis values.

    Parameters
    ----------
    axes : tuple[numpy.ndarray, ...]
        One vector of values per axis.

    Returns
    -------
    numpy.ndarray, shape (prod(axis sizes), len(axes))
        Every combination, one per row.
    """
    grids = np.meshgrid(*axes, indexing="ij")
    return np.stack([grid.ravel() for grid in grids], axis=1)


def _merge_touching_faces(rows: FloatArray, coordinate: int) -> FloatArray:
    """Merge face rows that touch end to end along one in-face coordinate.

    Two rows are on the same line when every column except this coordinate's lower and
    upper limits is equal. The rows are sorted by line and then by lower and upper limit.
    One sweep joins each run of consecutive same-line rows where the upper limit of a row
    equals the lower limit of the next row. A merged row keeps the first lower limit and
    the largest upper limit of its run. This is a sort-and-sweep merge.

    Parameters
    ----------
    rows : FloatArray
        Unique face rows as returned by :func:`_sorted_rows`, with ``2 * dimension`` columns.
    coordinate : int
        Zero-based position of the merged coordinate among the face's in-plane coordinates.

    Returns
    -------
    FloatArray
        Merged rows in line order. The caller restores canonical row order.

    Notes
    -----
    The sweep sees only consecutive rows. This is complete when the limits of one line do not
    overlap: a sorted line then satisfies ``upper[k] <= lower[k + 1]``, so only neighbors
    can touch. :func:`_corner_faces` supplies such lines (see its Notes).
    """
    if rows.shape[0] < 2:
        return rows
    dimension = rows.shape[1] // 2
    lower, upper = 2 + coordinate, dimension + 1 + coordinate
    line = [column for column in range(rows.shape[1]) if column not in (lower, upper)]
    # numpy.lexsort uses its last key as the primary key.
    order = np.lexsort(
        (rows[:, upper], rows[:, lower], *(rows[:, column] for column in reversed(line)))
    )
    ordered = rows[order]
    same_line = np.all(ordered[1:, line] == ordered[:-1, line], axis=1)
    touching = ordered[1:, lower] == ordered[:-1, upper]
    starts = np.flatnonzero(np.r_[True, ~(same_line & touching)])
    merged = ordered[starts].copy()
    merged[:, upper] = np.maximum.reduceat(ordered[:, upper], starts)
    return merged


def _corner_faces(region: CandidateRegion, policy: GeometryWorkPolicy) -> FloatArray:
    """Represent a rectilinear region by merged, exposed coordinate faces.

    A face row contains its axis, normalized plane coordinate, and normalized
    lower/upper coordinates in the other axes. Grid work is checked before
    allocation. Coplanar neighboring rectangles are merged in axis order.

    Parameters
    ----------
    region : CandidateRegion
        Corner-removal region with an axis-aligned proposal box.
    policy : GeometryWorkPolicy
        ``maximum_cells`` caps cell interiors plus boundary partition points;
        ``precision_digits`` sets the rounding of the face rows.

    Returns
    -------
    FloatArray
        Canonical rows with ``2 * dimension`` columns. Each row contains the face axis,
        its plane coordinate, and other-axis lower and upper limits.
        Empty rows describe completed empty geometry.

    Raises
    ------
    GeometryUnavailableError
        Partition work exceeds ``maximum_cells``.

    Notes
    -----
    Corner anchors partition coordinates into intervals and fixed-coordinate faces.
    Membership is constant within each piece. Representatives identify exposed boundaries,
    including isolated retained faces, edges, and points. Merged rows use ``precision_digits``
    decimal places.

    The merge joins faces along the in-plane coordinates in order, with one sort-and-sweep
    pass per coordinate (:func:`_merge_touching_faces`). Before its pass, each limit of a
    coordinate is one partition interval or one partition knot, so the limits on one line
    do not overlap. A pass forms unions of rows with equal limits in every earlier coordinate.
    Suppose two unions touched in an earlier coordinate. Their source rows at the start of
    the merged interval would also touch there, and the earlier pass would have joined them.
    One pass per coordinate therefore gives the same rows as repeated pairwise merging that
    always joins the first touching pair in the lowest coordinate. Each pass costs one sort,
    ``O(F log F)`` for ``F`` face rows. Limits are compared after ``precision_digits`` rounding.
    """
    maximum_cells = policy.maximum_cells
    box = region.membership_box if isinstance(region, CornerRemovalRegion) else region.sampling_box
    domain = region.bounds
    dimension = domain.dimension
    lower, upper = domain.unit_coordinates(box.as_array())
    cuts = region.cuts  # type: ignore[attr-defined]
    cut_coordinates = (
        domain.unit_coordinates(np.vstack([cut.anchor for cut in cuts]))
        if cuts
        else np.empty((0, dimension))
    )
    axes = tuple(
        np.unique(
            np.r_[
                lower[d],
                upper[d],
                [
                    cut_coordinates[index, d]
                    for index, cut in enumerate(cuts)
                    if box.lower[d] < cut.anchor[d] < box.upper[d]
                ],
            ]
        )
        for d in range(dimension)
    )
    shape = tuple(max(1, axis.size - 1) for axis in axes)
    count = int(np.prod(shape, dtype=object))
    strata_axes = tuple(
        np.sort(np.r_[axis, axis[:-1] + (axis[1:] - axis[:-1]) / 2]) for axis in axes
    )
    strata_shape = tuple(axis.size for axis in strata_axes)
    strata_count = int(np.prod(strata_shape, dtype=object))
    if count + strata_count > maximum_cells:
        raise GeometryUnavailableError("geometry exceeds maximum_cells", status="work-limit")
    # Each cell spans one interval per axis. A single-knot axis gives one degenerate interval.
    cells = _grid_rows(tuple(np.arange(size) for size in shape))
    cell_lows = np.column_stack([axes[d][cells[:, d]] for d in range(dimension)])
    cell_highs = np.column_stack(
        [axes[d][np.minimum(cells[:, d] + 1, axes[d].size - 1)] for d in range(dimension)]
    )
    centers = (cell_lows + cell_highs) / 2
    occupied = _inside_labels(region, domain.interpolate(centers)).reshape(shape)
    faces: list[np.ndarray] = []
    # An occupied cell exposes a face on each side whose neighbor is empty or outside the grid.
    for axis in range(dimension):
        other = [d for d in range(dimension) if d != axis]
        padding = [(1, 1) if d == axis else (0, 0) for d in range(dimension)]
        padded = np.pad(occupied, padding, constant_values=False)
        for side in (0, 1):
            neighbor = np.take(padded, np.arange(shape[axis]) + 2 * side, axis=axis)
            exposed = (occupied & ~neighbor).ravel()
            plane = axes[axis][np.minimum(cells[exposed, axis] + side, axes[axis].size - 1)]
            faces.append(
                np.column_stack(
                    (
                        np.full(plane.size, float(axis)),
                        plane,
                        cell_lows[np.ix_(exposed, other)],
                        cell_highs[np.ix_(exposed, other)],
                    )
                )
            )
    # Cell interiors do not represent isolated boundary sets. Include maximal
    # retained faces, edges, and points; pieces that immediately contain them identify
    # pieces already represented by full-dimensional exposed faces.
    strata = _grid_rows(tuple(np.arange(size) for size in strata_shape))
    strata_points = np.column_stack([strata_axes[d][strata[:, d]] for d in range(dimension)])
    strata_inside = _inside_labels(region, domain.interpolate(strata_points)).reshape(strata_shape)
    # Even strata indices are partition knots, so these axes are fixed for the piece.
    fixed = strata % 2 == 0
    covered = np.zeros(strata_shape, dtype=bool)
    for axis in range(dimension):
        padding = [(1, 1) if d == axis else (0, 0) for d in range(dimension)]
        padded = np.pad(strata_inside, padding, constant_values=False)
        before = np.take(padded, np.arange(strata_shape[axis]), axis=axis)
        after = np.take(padded, np.arange(strata_shape[axis]) + 2, axis=axis)
        covered |= fixed[:, axis].reshape(strata_shape) & (before | after)
    isolated = (strata_inside & ~covered).ravel() & np.any(fixed, axis=1)
    strata_lows = np.column_stack(
        [strata_axes[d][strata[:, d] - (strata[:, d] % 2)] for d in range(dimension)]
    )
    strata_highs = np.column_stack(
        [strata_axes[d][strata[:, d] + (strata[:, d] % 2)] for d in range(dimension)]
    )
    # A piece is reported as a face of its first fixed axis.
    first_fixed = np.argmax(fixed, axis=1)
    for axis in range(dimension):
        other = [d for d in range(dimension) if d != axis]
        selected = isolated & (first_fixed == axis)
        faces.append(
            np.column_stack(
                (
                    np.full(np.count_nonzero(selected), float(axis)),
                    strata_axes[axis][strata[selected, axis]],
                    strata_lows[np.ix_(selected, other)],
                    strata_highs[np.ix_(selected, other)],
                )
            )
        )
    digits = policy.precision_digits
    rows = _sorted_rows(np.vstack(faces).reshape(-1, 2 * dimension), digits)
    for coordinate in range(dimension - 1):
        rows = _merge_touching_faces(rows, coordinate)
    return _sorted_rows(rows, digits)


def _convex_vertices(region: CandidateRegion, policy: GeometryWorkPolicy) -> FloatArray:
    """Return canonical normalized boundary vertices for convex candidates.

    Parameters
    ----------
    region : CandidateRegion
        Box, fitted or pending hull, or planar candidate.
    policy : GeometryWorkPolicy
        ``maximum_cells`` caps box corners, ``maximum_combinations`` caps planar intersection
        candidates, and ``precision_digits`` sets the rounding. Stored fitted-hull vertices do
        not require enumeration.

    Returns
    -------
    FloatArray
        Distinct boundary rows in domain unit coordinates, rounded to ``precision_digits``
        decimal places. Empty rows describe completed empty geometry.

    Raises
    ------
    GeometryUnavailableError
        Work or arithmetic limits prevent reconstruction, or positive configured membership
        tolerance cannot be certified from nominal geometry. A Qhull failure on the reduced
        vertices gives status ``arithmetic-unavailable``.
    ValueError
        The region representation is unsupported.

    Notes
    -----
    Convex sets are determined by their vertices. Redundant points can be removed without
    changing the represented set. A box-kind region (see :func:`_box_description`), such as an
    unfitted hull or a planar region without cuts, enters as the corners of its box. A box with
    ``k`` positive-width coordinates has ``2**k`` distinct corners, and ``maximum_cells``
    limits that count. A planar region with cuts and without evidence reconstructs its
    envelope with its cuts.
    The rank check uses NumPy's singular-value tolerance. Qhull, the convex-hull library that
    SciPy calls, uses its own roundoff estimate. A nearly flat vertex set can pass the rank
    check and still make Qhull report a flat initial simplex. The canonical vertex set is then
    not established, so the comparison reports unavailable geometry instead of a key or a change.
    """
    box = _box_description(region)
    if box is not None:
        # A zero-width coordinate contributes one value, so a flat box has fewer corners.
        if 2 ** int(np.count_nonzero(box.lower < box.upper)) > policy.maximum_cells:
            raise GeometryUnavailableError("geometry exceeds maximum_cells", status="work-limit")
        unit_box = region.bounds.unit_coordinates(box.as_array())
        if np.any(~np.isfinite(unit_box)):
            raise GeometryUnavailableError(
                "normalized candidate geometry is unavailable", status="arithmetic-unavailable"
            )
        # Every corner of a box is a vertex, so no hull reduction is needed.
        return _sorted_rows(
            _grid_rows(tuple(np.unique(pair) for pair in zip(*unit_box, strict=True))),
            policy.precision_digits,
        )
    if isinstance(region, ConvexHullRegion) and region.vertices is not None:
        if region.classification_tolerance is not None and region.classification_tolerance > 0.0:
            raise GeometryUnavailableError(
                "configured membership tolerance cannot be certified from nominal hull vertices",
                status="membership-tolerance",
            )
        points = region.vertices
    elif isinstance(region, PlanarRegion):
        if region.cuts and region.tolerance is not None and region.tolerance > 0.0:
            raise GeometryUnavailableError(
                "configured membership tolerance cannot be certified from nominal planar geometry",
                status="membership-tolerance",
            )
        if region.definition is None:
            # A region without evidence is its envelope cut by its cuts; pass that envelope.
            region = region.generated(
                np.empty((0, region.bounds.dimension)), region.cuts, envelope=region.sampling_box
            )
        points, _, _ = region.convex_hull(maximum_candidates=policy.maximum_combinations)
    else:
        raise ValueError("unsupported candidate geometry comparison")
    normalized = region.bounds.unit_coordinates(points)
    if np.any(~np.isfinite(normalized)):
        raise GeometryUnavailableError(
            "normalized candidate geometry is unavailable", status="arithmetic-unavailable"
        )
    if normalized.shape[0] > normalized.shape[1] and normalized.shape[1] > 1:
        span = np.ptp(normalized, axis=0)
        # A coordinate narrower than the comparison resolution adds no vertex after rounding.
        active = span > 10.0**-policy.precision_digits
        if np.count_nonzero(active) > 1:
            reduced = normalized[:, active]
            if np.linalg.matrix_rank(reduced - reduced[0]) == reduced.shape[1]:
                # SciPy loads at the first hull, so importing designoptpy.sso stays light.
                # The except clause below needs QhullError in this scope.
                from scipy.spatial import ConvexHull, QhullError

                try:
                    hull = ConvexHull(reduced)
                except QhullError as error:
                    raise GeometryUnavailableError(
                        "candidate hull arithmetic is unavailable",
                        status="arithmetic-unavailable",
                    ) from error
                normalized = normalized[hull.vertices]
    return _sorted_rows(normalized, policy.precision_digits)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GeometryDescription(ImmutableArrayRecord):
    """Store the normalized description of one region that the geometry comparisons use.

    Coordinates are normalized to the declared domain, ``(x - lower) / width``, and rounded to
    ``GeometryWorkPolicy.precision_digits`` decimal places. Row sets are unique and sorted in
    increasing lexicographic order. Arrays are read-only.

    Attributes
    ----------
    kind : str
        ``"box"``, ``"convex"``, or ``"corner"``: the description that the region enters the
        comparisons with, also when the description is incomplete.
    bounds : FloatArray | None
        Shape ``(2, d)``: the lower and upper limits of the description in normalized
        coordinates. ``"box"``: equal to ``boundary``. ``"convex"``: the columnwise minimum
        and maximum of the vertex rows. ``"corner"``: the plane coordinate of each face row
        updates the column of its face axis, and its other-axis limits update the other
        columns. ``None`` when incomplete, or when ``boundary`` has no row (empty geometry).
    boundary : FloatArray | None
        ``"box"``: the ``(2, d)`` matrix of the rounded lower and upper endpoints.
        ``"convex"``: the ``(n, d)`` sorted unique rounded vertices. ``"corner"``: the
        ``(n, 2 d)`` merged exposed-face rows: the zero-based face axis, the plane coordinate,
        then the lower limits and the upper limits of the other coordinates in increasing
        coordinate order. Zero rows describe completed empty geometry. ``None`` when
        incomplete.
    complete : bool
        Whether the description was built within the work and arithmetic limits.
    status : str
        ``"complete"``, or the status of the unavailable-geometry error that stopped the
        description: ``"work-limit"``, ``"arithmetic-unavailable"``,
        ``"membership-tolerance"``, or ``"hull-consistency"``.
    """

    kind: str
    bounds: FloatArray | None
    boundary: FloatArray | None
    complete: bool
    status: str


def describe_geometry(
    region: CandidateRegion, *, policy: GeometryWorkPolicy = _DEFAULT_GEOMETRY_WORK
) -> GeometryDescription:
    """Return the canonical normalized description that the geometry comparisons use.

    The function builds the description of :func:`geometry_change` and
    :func:`geometry_is_subset` with the same private steps, so the record is exactly what the
    comparisons compare:

    - a bounding-box region, an unfitted hull, and a planar region without cuts are boxes
      (kind ``"box"``): the fitted box, the pending box, or the envelope, or the domain when
      the region is uninitialized;
    - a fitted hull and a planar region with cuts are convex sets (kind ``"convex"``),
      described by their vertices; a positive configured membership tolerance gives an
      incomplete record with status ``"membership-tolerance"``, the planar reconstruction is
      limited by ``maximum_combinations`` (``"work-limit"``) and by its arithmetic
      (``"arithmetic-unavailable"``);
    - a corner-removal region is described by its merged exposed faces (kind ``"corner"``),
      limited by ``maximum_cells`` (``"work-limit"``).

    Parameters
    ----------
    region : CandidateRegion
        Bounding-box, convex-hull, planar, or corner-removal region.
    policy : GeometryWorkPolicy, default=GeometryWorkPolicy()
        Work limits and ``precision_digits``, the rounding of the description.

    Returns
    -------
    GeometryDescription
        Kind, bounds, boundary, completion flag, and status. Every unavailable-geometry error
        of the description path gives an incomplete record: ``complete=False``,
        ``bounds=None``, ``boundary=None``, the kind of the attempted description, and the
        status of the error.

    Raises
    ------
    TypeError
        ``policy`` is not a ``GeometryWorkPolicy``.
    ValueError
        The region is analytical or custom (``"unsupported candidate geometry
        description"``), or the region itself is invalid, for example a planar region with
        evidence but without an envelope.

    Notes
    -----
    One normalized format lets one metric compare different representations: a box enters a
    comparison with convex geometry as its corners, and a convex set is the convex hull of its
    vertices, so redundant points can be dropped without changing the set. Rounding gives
    every path one resolution, so rows that differ only by floating-point error become one row
    and equal sets compare as zero. The supported numeric domain is finite normalized
    coordinates; a description whose normalized coordinates are not finite is incomplete with
    status ``"arithmetic-unavailable"``.
    """
    policy = _work_policy(policy, None)
    box = _box_description(region)
    if box is not None:
        endpoints = np.round(
            region.bounds.unit_coordinates(box.as_array()), policy.precision_digits
        )
        return GeometryDescription(
            kind="box", bounds=endpoints, boundary=endpoints, complete=True, status="complete"
        )
    if isinstance(region, CornerRemovalRegion):
        kind = "corner"
    elif isinstance(region, (ConvexHullRegion, PlanarRegion)):
        kind = "convex"
    else:
        raise ValueError("unsupported candidate geometry description")
    try:
        boundary = (
            _corner_faces(region, policy) if kind == "corner" else _convex_vertices(region, policy)
        )
    except GeometryUnavailableError as error:
        return GeometryDescription(
            kind=kind, bounds=None, boundary=None, complete=False, status=error.status
        )
    return GeometryDescription(
        kind=kind,
        bounds=_description_bounds(boundary, corner=kind == "corner"),
        boundary=boundary,
        complete=True,
        status="complete",
    )


def _description_bounds(boundary: FloatArray, *, corner: bool) -> FloatArray | None:
    """Return the normalized lower and upper limits of a vertex or face description.

    Parameters
    ----------
    boundary : FloatArray
        Rounded vertex rows ``(n, d)``, or corner face rows ``(n, 2 d)`` as
        :func:`_corner_faces` returns them.
    corner : bool
        True for face rows.

    Returns
    -------
    FloatArray | None
        Shape ``(2, d)``: the columnwise limits. For face rows, the plane coordinate of each
        row updates the column of its face axis, and its other-axis lower and upper limits
        update the other columns. ``None`` for a description without rows.
    """
    if not boundary.shape[0]:
        return None
    if not corner:
        return np.vstack((np.min(boundary, axis=0), np.max(boundary, axis=0)))
    dimension = boundary.shape[1] // 2
    lower = np.full(dimension, np.inf)
    upper = np.full(dimension, -np.inf)
    for axis in range(dimension):
        faces = boundary[boundary[:, 0] == axis]
        if not faces.shape[0]:
            continue
        other = [column for column in range(dimension) if column != axis]
        lower[axis] = min(lower[axis], float(np.min(faces[:, 1])))
        upper[axis] = max(upper[axis], float(np.max(faces[:, 1])))
        lower[other] = np.minimum(lower[other], np.min(faces[:, 2 : 1 + dimension], axis=0))
        upper[other] = np.maximum(upper[other], np.max(faces[:, 1 + dimension :], axis=0))
    return np.vstack((lower, upper))


def _directed_convex_distance(source: FloatArray, target: FloatArray, tolerance: float) -> float:
    """Compute the largest source-vertex distance to a target convex set.

    Parameters
    ----------
    source, target : FloatArray
        Finite normalized vertex matrices with equal coordinate counts.
    tolerance : float
        Primal and dual feasibility tolerance of every linear program, in normalized domain
        units: ``GeometryWorkPolicy.linear_program_tolerance``, in ``[1e-10, 1e-3]``.

    Returns
    -------
    float
        Directed L-infinity distance. Empty inputs use zero for matching shapes and one otherwise.
        Public containment handles empty sets before calling this helper.

    Raises
    ------
    GeometryUnavailableError
        A linear program cannot establish its minimum distance.

    Notes
    -----
    L-infinity distance is the largest absolute coordinate difference.
    Nonnegative vertex weights that sum to one describe the target's convex combinations.
    One linear program minimizes the coordinate residual for each source vertex.
    A source vertex that equals a target vertex has distance exactly zero: the weight one on
    that target vertex gives a zero residual. Such a vertex therefore gets no program. Both
    matrices come from :func:`_sorted_rows`, so equal vertices have equal rounded values.
    A solver failure on a skipped vertex cannot occur, so it cannot report unavailable
    arithmetic.
    The caller checks the optional solve budget before this helper starts. That budget counts
    every planned vertex, also the skipped ones, so work-limit statuses do not depend on the
    skip.
    """
    if not source.size or not target.size:
        return 0.0 if source.shape == target.shape else 1.0
    target_rows = set(map(tuple, target.tolist()))
    source = source[[tuple(row) not in target_rows for row in source.tolist()]]
    n, dimension = target.shape
    matrix = np.vstack(
        (np.c_[target.T, -np.ones(dimension)], np.c_[-target.T, -np.ones(dimension)])
    )
    objective = np.r_[np.zeros(n), 1.0]
    # Only the right-hand side of the inequalities depends on the source vertex.
    weights_sum = np.r_[np.ones(n), 0.0][None, :]
    variable_bounds = [(0.0, None)] * (n + 1)
    solver_options = {
        "primal_feasibility_tolerance": tolerance,
        "dual_feasibility_tolerance": tolerance,
    }
    # SciPy loads at the first linear program, so importing designoptpy.sso stays light.
    from scipy.optimize import linprog

    distance = 0.0
    for point in source:
        result = linprog(
            objective,
            A_ub=matrix,
            b_ub=np.r_[point, -point],
            A_eq=weights_sum,
            b_eq=[1.0],
            bounds=variable_bounds,
            method="highs",
            options=solver_options,
        )
        if not result.success:
            raise GeometryUnavailableError(
                "candidate geometry distance failed", status="arithmetic-unavailable"
            )
        distance = max(distance, float(result.fun))
    return distance


def _preflight_convex_distance(
    source: FloatArray,
    target: FloatArray,
    policy: GeometryWorkPolicy,
    *,
    symmetric: bool,
) -> None:
    """Require the convex proof's solve count to fit the caller's optional budget.

    Parameters
    ----------
    source, target : FloatArray
        Normalized boundary matrices with one vertex per row.
    policy : GeometryWorkPolicy
        Optional linear-program count budget.
    symmetric : bool
        Count both directions when calculating a symmetric set change.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    GeometryUnavailableError
        The planned solves exceed ``maximum_linear_programs``.

    Each source vertex plans one linear program. A symmetric comparison also
    plans one linear program for each target vertex. The count includes the vertices that
    :func:`_directed_convex_distance` skips because they equal a target vertex, so the
    work-limit status does not depend on that skip.
    """
    if not source.shape[0] or not target.shape[0]:
        return
    solves = source.shape[0] + (target.shape[0] if symmetric else 0)
    if policy.maximum_linear_programs is not None and solves > policy.maximum_linear_programs:
        raise GeometryUnavailableError(
            "convex comparison exceeds maximum_linear_programs", status="work-limit"
        )


def geometry_change(
    prior: CandidateRegion,
    current: CandidateRegion,
    *,
    policy: GeometryWorkPolicy = _DEFAULT_GEOMETRY_WORK,
    maximum_cells: int | None = None,
) -> float:
    """Compare bounded sets in normalized domain coordinates.

    Two boxes use the largest corresponding endpoint difference. A box is a bounding-box
    region, an unfitted hull, or a planar region without cuts.
    Other convex sets use symmetric L-infinity Hausdorff distance. Two corner-removal regions
    compare canonical exposed-face arrays. The function returns one if their array shapes or
    face-axis columns differ. Otherwise it returns the largest difference between
    corresponding face coordinates. Empty matching arrays return zero.
    Unsupported analytical/custom geometry raises rather than certifying
    convergence.

    L-infinity distance uses the largest absolute coordinate difference.
    Hausdorff distance takes the largest distance from either set to its nearest
    point in the other set. The corner face rule is a representation-based
    surrogate, not an explicit connectivity test or a Hausdorff calculation.
    Matching row counts and axes do not establish matching face connections.

    Every description path, box endpoints, convex vertices, and corner faces, rounds to
    ``policy.precision_digits`` decimal places, default twelve, in normalized domain
    coordinates. Equal sets therefore compare as zero in every path, and a movement below
    about half a unit of that last digit can round to zero. The paths differ in metric only.
    A box compared with a hull or a planar region uses the convex distance, so equal sets in
    different representations also compare as zero.

    Positive configured membership tolerance on cut or fitted-hull geometry is
    unavailable. The nominal boundary does not represent that accepted set.
    The optional linear-program budget applies to the whole comparison. It counts one program
    per vertex of both descriptions. Each convex-distance program solves with the feasibility
    and optimality tolerances ``policy.linear_program_tolerance``, default 1e-9 in normalized
    domain units.

    Two equal convex descriptions return exactly zero without a linear program, for example
    a region compared with itself. A vertex that both descriptions share also needs no
    program, because its distance is exactly zero. The budget test runs before these skips,
    so work-limit statuses stay the same. A skipped program cannot fail, so it cannot make
    the comparison report unavailable arithmetic.

    Parameters
    ----------
    prior, current : CandidateRegion
        Candidates with identical declared domains. Custom prior geometry can provide
        a ``geometry_change`` hook receiving the current region and policy.
    policy : GeometryWorkPolicy
        Reconstruction-cell, planar-combination, and linear-program count budgets, the
        rounding precision, and the linear-program tolerance. The optional linear-program
        budget defaults to unrestricted.
    maximum_cells : int or None
        Optional positive override of ``policy.maximum_cells``, the cap on corner cells and
        on the corners of a box compared with convex geometry. Two boxes need no corners.
        Planar reconstructions keep ``policy.maximum_combinations``.

    Returns
    -------
    float
        Nonnegative normalized change. Identical completed empty geometry has zero change.

    Raises
    ------
    GeometryUnavailableError
        Work, arithmetic, or configured membership prevents completion of the
        selected geometry comparison.
    ValueError
        Domains differ, custom output is invalid, or a representation combination is unsupported.
    """
    policy = _work_policy(policy, maximum_cells)
    if not np.array_equal(prior.bounds.as_array(), current.bounds.as_array()):
        raise ValueError("geometry domains must match")
    custom_change = getattr(prior, "geometry_change", None)
    if callable(custom_change):
        value = np.asarray(custom_change(current, policy=policy))
        if value.ndim != 0 or np.iscomplexobj(value) or not np.isfinite(value) or value < 0:
            raise ValueError("geometry_change must return a finite nonnegative real scalar")
        return float(value)
    prior_box, current_box = _box_description(prior), _box_description(current)
    if prior_box is not None and current_box is not None:
        # Two boxes compare their endpoints; no corner enumeration or solver is needed.
        digits = policy.precision_digits
        return float(
            np.max(
                np.abs(
                    np.round(prior.bounds.unit_coordinates(prior_box.as_array()), digits)
                    - np.round(prior.bounds.unit_coordinates(current_box.as_array()), digits)
                )
            )
        )
    if isinstance(prior, CornerRemovalRegion) and isinstance(current, CornerRemovalRegion):
        first = _corner_faces(prior, policy)
        second = first if current is prior else _corner_faces(current, policy)
        if first.shape != second.shape or not np.array_equal(first[:, 0], second[:, 0]):
            return 1.0
        return float(np.max(np.abs(first[:, 1:] - second[:, 1:]))) if first.size else 0.0
    if isinstance(prior, CornerRemovalRegion) or isinstance(current, CornerRemovalRegion):
        raise ValueError("unsupported mixed candidate geometry comparison")
    first = _convex_vertices(prior, policy)
    # A region compared with itself, as for the final geometry evidence of a run, needs its
    # description once; the description is a pure function of the region and the policy.
    second = first if current is prior else _convex_vertices(current, policy)
    _preflight_convex_distance(first, second, policy, symmetric=True)
    if first.shape == second.shape and np.array_equal(first, second):
        # Equal vertex sets describe one convex set, so the Hausdorff distance is exactly zero.
        return 0.0
    tolerance = policy.linear_program_tolerance
    return max(
        _directed_convex_distance(first, second, tolerance),
        _directed_convex_distance(second, first, tolerance),
    )


def geometry_change_evidence(
    prior: CandidateRegion,
    current: CandidateRegion,
    *,
    policy: GeometryWorkPolicy = _DEFAULT_GEOMETRY_WORK,
) -> GeometryEvidence:
    """Return a complete change or an explicit unavailable comparison.

    Work limits and unsupported numerical calculations produce ``None`` change.
    They cannot certify convergence. Invalid inputs and unsupported custom
    geometry still raise their validation errors. Candidate regions stay usable
    for membership and subsequent sampling.

    Parameters
    ----------
    prior, current : CandidateRegion
        Candidates with identical declared domains.
    policy : GeometryWorkPolicy
        Limits used by :func:`geometry_change`.

    Returns
    -------
    GeometryEvidence
        Change, completion flag, and status. Unavailable change remains ``None``.

    Notes
    -----
    This reporting boundary preserves the candidate when a comparison cannot certify convergence.
    It catches geometry unavailability only; validation errors still reach the caller.
    """
    try:
        change = geometry_change(prior, current, policy=policy)
    except GeometryUnavailableError as error:
        return GeometryEvidence(None, False, error.status)
    return GeometryEvidence(change, True, "complete")


def geometry_is_subset(
    proposed: CandidateRegion,
    container: CandidateRegion,
    *,
    policy: GeometryWorkPolicy = _DEFAULT_GEOMETRY_WORK,
    maximum_cells: int | None = None,
) -> bool:
    """Prove containment for convex or same-kind corner candidates.

    Two boxes (see :func:`geometry_change`) compare their endpoints after rounding to
    ``policy.precision_digits``, without a tolerance. Other convex comparisons solve linear
    programming (LP) distance problems with the normalized tolerance
    ``policy.linear_program_tolerance``, default 1e-9. A proposed vertex is contained when its
    infinity-norm distance to the container is at most that tolerance; the allowance absorbs
    the solver error of a boundary vertex.
    Corner comparisons check every cell and face in the common axis partition,
    within the explicit point-work cap. Mixed corner/convex containment raises an error instead of
    making an unproved containment claim.

    Positive configured membership tolerance on cut or fitted-hull geometry
    raises GeometryUnavailableError. Default and explicit zero tolerance use
    nominal geometry. Empty proposed convex geometry is contained in any
    matching-domain convex container. The same region object as the container is contained
    without a proof, because it describes the same set. A proposed vertex that is also a
    container vertex needs no linear program; the budget still counts it.

    Parameters
    ----------
    proposed, container : CandidateRegion
        Proposed geometry and its containing candidate. Different declared domains return false.
        A custom proposal can supply ``is_geometry_subset_of(container, policy=policy)``.
    policy : GeometryWorkPolicy
        Reconstruction-cell, planar-combination, and linear-program count budgets, the
        rounding precision of the convex vertices, and the linear-program tolerance and
        containment allowance.
    maximum_cells : int or None
        Optional positive override of ``policy.maximum_cells``, the cap on partition cells and
        on the corners of a box tested against convex geometry. Planar reconstructions keep
        ``policy.maximum_combinations``.

    Returns
    -------
    bool
        Whether every proposed point lies in the container under the supported proof policy.
        A nonempty convex proposal is not contained in an empty convex container.

    Raises
    ------
    GeometryUnavailableError
        Work, arithmetic, or configured membership prevents certification.
    TypeError
        A custom containment hook does not return a Boolean.
    ValueError
        Inputs or the representation combination are unsupported.
    """
    policy = _work_policy(policy, maximum_cells)
    if not np.array_equal(proposed.bounds.as_array(), container.bounds.as_array()):
        return False
    if proposed is container:
        # An unchanged region needs no proof, also when its tolerance or size prevents one.
        return True
    custom_subset = getattr(proposed, "is_geometry_subset_of", None)
    if callable(custom_subset):
        value = custom_subset(container, policy=policy)
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError("is_geometry_subset_of must return bool")
        return bool(value)
    if isinstance(proposed, CornerRemovalRegion) and isinstance(container, CornerRemovalRegion):
        # Both evidence boxes also bound membership, so their limits are partition knots too.
        axes = _corner_partition_axes(
            proposed.bounds,
            (*proposed.cuts, *container.cuts),
            np.vstack((proposed.membership_box.as_array(), container.membership_box.as_array())),
        )
        if int(np.prod([axis.size for axis in axes], dtype=object)) > policy.maximum_cells:
            raise GeometryUnavailableError(
                "trimmer geometry exceeds maximum_cells", status="work-limit"
            )
        points = _grid_rows(tuple(axes))
        return not bool(
            np.any(_inside_labels(proposed, points) & ~_inside_labels(container, points))
        )
    if isinstance(proposed, CornerRemovalRegion) or isinstance(container, CornerRemovalRegion):
        raise ValueError("unsupported mixed trimmer geometry containment")
    proposed_box, container_box = _box_description(proposed), _box_description(container)
    if proposed_box is not None and container_box is not None:
        # A box lies in a box exactly when its rounded endpoints lie within the container's.
        digits = policy.precision_digits
        inner = np.round(proposed.bounds.unit_coordinates(proposed_box.as_array()), digits)
        outer = np.round(proposed.bounds.unit_coordinates(container_box.as_array()), digits)
        return bool(np.all(outer[0] <= inner[0]) and np.all(inner[1] <= outer[1]))
    source = _convex_vertices(proposed, policy)
    target = _convex_vertices(container, policy)
    if not source.shape[0]:
        return True
    if not target.shape[0]:
        return False
    _preflight_convex_distance(source, target, policy, symmetric=False)
    # The containment allowance is the solver tolerance: a solve at tolerance t can report a
    # boundary vertex at a distance of order t.
    tolerance = policy.linear_program_tolerance
    return _directed_convex_distance(source, target, tolerance) <= tolerance
