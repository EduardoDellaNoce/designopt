# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare candidate regions and prove containment in normalized coordinates.

Component solution space optimization (SSO) measures how much a region changed
(:func:`geometry_change`) and proves that a region lies in another
(:func:`geometry_is_subset`). A comparison completes or raises
:class:`GeometryUnavailableError`. It never reports an unproved change or containment.

Each region first becomes a description in the normalized coordinates ``(x - lower) / width``
of its declared domain. :func:`describe_geometry` returns it as a
:class:`GeometryDescription`. There are three kinds:

- Box: a bounding-box region, an unfitted hull, and a planar region without cuts classify by
  one box alone. The description is the box endpoints.
- Convex: a fitted hull and a planar region with cuts are convex sets. A convex set is the
  convex hull of its vertices, so the description is the vertex set without redundant
  points. A box compared with convex geometry enters as its corners.
- Corner: the anchors of a corner-removal region partition each coordinate into intervals
  and knots, and membership is constant on each piece. The description is the exposed faces
  of the occupied pieces, merged where they touch. It includes isolated retained faces,
  edges, and points, which no cell interior represents.

Every description is rounded to ``GeometryWorkPolicy.precision_digits`` decimal places. Rows
that differ only by floating-point error then become one row, so equal sets compare as zero,
also in different representations.

The L-infinity distance is the largest absolute coordinate difference. Two boxes compare
their endpoints. Two convex sets use the symmetric L-infinity Hausdorff distance: the largest
distance from a point of either set to the nearest point of the other. The distance from a
point to a convex set is a convex function, so its largest value over a convex set occurs at
a vertex. One linear program (LP) per vertex therefore gives the directed distance. The LP
minimizes the residual over the convex weights of the target vertices. Two corner regions
compare their face rows one to one. This rule is a surrogate of the representation, not a
Hausdorff distance or a connectivity test. Corner geometry is not compared with convex
geometry.

A box lies in a box when its rounded endpoints lie inside. A convex set lies in a convex
container when every vertex lies within the LP tolerance of the container; the allowance
absorbs the solver error at a boundary vertex. Two corner regions are tested at every cell and
face of their common partition.

Limits: a positive configured membership tolerance of a fitted hull or of a planar region with
cuts makes a comparison unavailable, because the nominal boundary does not describe the
accepted set. The work limits of :class:`GeometryWorkPolicy` bound the enumeration; a reached
limit gives an unavailable result, not a cheaper proof. A custom region takes part through the
:class:`~designoptpy.sso.regions.base.GeometryComparable` hooks. Analytical regions are not
supported.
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
    """Require a built-in region or a region with both :class:`GeometryComparable` hooks.

    The check covers the interface only. Each comparison validates the result of a hook.

    Raises
    ------
    TypeError
        A custom region lacks the change or the containment hook.
    """
    if not isinstance(
        region, (BoundingBoxRegion, ConvexHullRegion, CornerRemovalRegion, PlanarRegion)
    ) and not isinstance(region, GeometryComparable):
        raise TypeError("candidate region requires GeometryComparable capability")


def _work_policy(policy: GeometryWorkPolicy, maximum_cells: int | None) -> GeometryWorkPolicy:
    """Return ``policy``, or a copy with a positive ``maximum_cells`` when one is given.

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
    """Return the rows rounded to ``precision_digits`` decimals, unique, in lexicographic order.

    Two values on opposite sides of a rounding boundary still differ after rounding.
    """
    return np.unique(np.round(values, precision_digits), axis=0)


def _box_description(region: CandidateRegion) -> Box | None:
    """Return the box that a box-kind region is, in physical coordinates, or ``None``.

    The box is the fitted box of a bounding-box region (the domain without one), the pending
    box of an unfitted hull (the domain when uninitialized), or the envelope of a planar
    region without cuts.
    """
    if isinstance(region, BoundingBoxRegion):
        return region.box or region.bounds
    if isinstance(region, ConvexHullRegion) and region.vertices is None:
        return region.sampling_box
    if isinstance(region, PlanarRegion) and not region.cuts:
        return region.sampling_box
    return None


def _grid_rows(axes: tuple[np.ndarray, ...]) -> np.ndarray:
    """Return every combination of one value per axis, one per row, in ``itertools.product`` order.

    The result has shape ``(prod(axis sizes), len(axes))`` and the dtype of the axis values.
    """
    grids = np.meshgrid(*axes, indexing="ij")
    return np.stack([grid.ravel() for grid in grids], axis=1)


def _merge_touching_faces(rows: FloatArray, coordinate: int) -> FloatArray:
    """Merge face rows that touch end to end along one in-plane coordinate (sort-and-sweep).

    Two rows lie on the same line when every column except the limits of ``coordinate`` is
    equal. The rows are sorted by line and then by limits. One sweep joins each run of
    same-line rows where the upper limit of a row equals the lower limit of the next. A merged
    row keeps the first lower limit and the largest upper limit of its run.

    Parameters
    ----------
    rows : FloatArray, shape (n_rows, 2 * dimension)
        Unique face rows from :func:`_sorted_rows`.
    coordinate : int
        Zero-based position of the merged coordinate among the in-plane coordinates.

    Returns
    -------
    FloatArray
        Merged rows in line order, not in canonical order.

    Notes
    -----
    The sweep sees only consecutive rows. It is complete when the limits of one line do not
    overlap, because a sorted line then has ``upper[k] <= lower[k + 1]``. :func:`_corner_faces`
    supplies such lines.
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
    """Return the corner description: the merged exposed faces of a corner-removal region.

    The module docstring describes the partition. The function tests the center of each piece,
    checks the grid size before it allocates the grid, and merges coplanar touching faces in
    coordinate order.

    Parameters
    ----------
    region : CandidateRegion
        Corner-removal region.
    policy : GeometryWorkPolicy
        ``maximum_cells`` caps the cells plus the boundary pieces; ``precision_digits`` sets
        the rounding.

    Returns
    -------
    FloatArray, shape (n_faces, 2 * dimension)
        Canonical rows: face axis, plane coordinate, then the lower and the upper limits of
        the other coordinates, in normalized coordinates. Zero rows describe empty geometry.

    Raises
    ------
    GeometryUnavailableError
        Status ``work-limit``: the partition exceeds ``maximum_cells``.

    Notes
    -----
    One sort-and-sweep pass per in-plane coordinate (:func:`_merge_touching_faces`) gives the
    same rows as repeated pairwise merging that always joins the first touching pair in the
    lowest coordinate. Before its pass, each limit of a coordinate is one partition interval
    or one knot, so the limits on one line do not overlap. If two unions of a pass touched in
    an earlier coordinate, their source rows would touch there too, and the earlier pass would
    have joined them. Each pass costs one sort, ``O(F log F)`` for ``F`` face rows.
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
    """Return the convex description: canonical normalized vertices of a convex region.

    A box-kind region enters as its corners: ``2**k`` corners for ``k`` positive-width
    coordinates. A planar region with cuts and without evidence is its envelope cut by its
    cuts.

    Parameters
    ----------
    region : CandidateRegion
        Box-kind region, fitted hull, or planar region.
    policy : GeometryWorkPolicy
        ``maximum_cells`` caps the box corners, ``maximum_combinations`` caps the planar
        intersection candidates, and ``precision_digits`` sets the rounding.

    Returns
    -------
    FloatArray, shape (n_vertices, dimension)
        Rounded unique vertices in normalized coordinates. Zero rows describe empty geometry.

    Raises
    ------
    GeometryUnavailableError
        Status ``work-limit``, ``arithmetic-unavailable`` (for example a Qhull failure on the
        vertices), or ``membership-tolerance`` (a positive configured tolerance).
    ValueError
        The region type is not supported.

    Notes
    -----
    The rank check uses the NumPy singular-value tolerance. Qhull, the convex-hull library
    that SciPy calls, uses its own roundoff estimate. A nearly flat vertex set can pass the
    rank check and still make Qhull fail. The vertex set is then not established, so the
    function reports unavailable geometry.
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
    """Normalized description of one region, as the geometry comparisons use it.

    The module docstring defines the kinds. Coordinates are normalized and rounded. Vertex and
    face rows are unique and sorted in increasing lexicographic order. Arrays are read-only.

    Attributes
    ----------
    kind : str
        ``"box"``, ``"convex"``, or ``"corner"``. An incomplete record keeps the kind of the
        attempted description.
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
    """Return the normalized description that the geometry comparisons use for ``region``.

    The function uses the steps of :func:`geometry_change` and :func:`geometry_is_subset`, so
    the record is exactly what they compare. A caller can inspect and keep it.

    Parameters
    ----------
    region : CandidateRegion
        Bounding-box, convex-hull, planar, or corner-removal region.
    policy : GeometryWorkPolicy, default=GeometryWorkPolicy()
        Work limits and rounding of the description.

    Returns
    -------
    GeometryDescription
        The description. An unavailable-geometry error gives an incomplete record with the
        status of the error, for example a reached work limit or normalized coordinates that
        are not finite.

    Raises
    ------
    TypeError
        ``policy`` is not a ``GeometryWorkPolicy``.
    ValueError
        The region is analytical or custom, or the region itself is invalid, for example a
        planar region with evidence but without an envelope.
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
    """Return the ``(2, d)`` limits of vertex rows, or of face rows when ``corner`` is True.

    :attr:`GeometryDescription.bounds` states the rule. ``None`` for a description without rows.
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
    """Return the directed L-infinity distance from the source vertices to the target hull.

    One linear program per source vertex gives its distance (see the module docstring). A
    source vertex equal to a target vertex has distance exactly zero, so it gets no program.

    Parameters
    ----------
    source, target : FloatArray
        Finite normalized vertex rows from :func:`_sorted_rows`, with equal column counts.
    tolerance : float
        Primal and dual feasibility tolerance of every program,
        ``GeometryWorkPolicy.linear_program_tolerance``.

    Returns
    -------
    float
        The largest vertex distance. For an empty input: zero when the shapes match, otherwise
        one.

    Raises
    ------
    GeometryUnavailableError
        Status ``arithmetic-unavailable``: a linear program fails.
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
    """Require the planned linear programs to fit ``policy.maximum_linear_programs``.

    Each source vertex plans one program, and with ``symmetric`` each target vertex too. The
    count includes the vertices that :func:`_directed_convex_distance` skips, so the work-limit
    status does not depend on the skip.

    Raises
    ------
    GeometryUnavailableError
        Status ``work-limit``: the planned programs exceed the cap.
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
    """Return the normalized change between two regions of the same domain.

    The module docstring defines the metrics. Two box-kind regions return the largest endpoint
    difference, two corner regions the largest difference of corresponding face coordinates,
    and other convex pairs the symmetric L-infinity Hausdorff distance. Two corner
    descriptions with different shapes or face axes return 1.0. A movement below about half a
    unit of the last rounded digit can give zero. Two equal convex descriptions, such as a
    region compared with itself, return exactly zero without a linear program; the
    linear-program cap still counts their vertices.

    Parameters
    ----------
    prior, current : CandidateRegion
        Regions with identical declared domains. A custom ``prior`` can provide a
        ``geometry_change(current, policy=policy)`` hook (see
        :class:`~designoptpy.sso.regions.base.GeometryComparable`).
    policy : GeometryWorkPolicy, default=GeometryWorkPolicy()
        Work limits, rounding, and linear-program tolerance. The linear-program cap applies to
        the whole comparison: one program per vertex of both descriptions.
    maximum_cells : int or None, default=None
        Positive override of ``policy.maximum_cells``: the cap on the corner partition and on
        the corners of a box compared with convex geometry. ``None`` keeps the policy value.

    Returns
    -------
    float
        Finite nonnegative change. Two empty descriptions of the same kind give zero.

    Raises
    ------
    GeometryUnavailableError
        A work limit, the arithmetic, or a positive configured membership tolerance prevents
        the comparison.
    TypeError
        ``policy`` is not a ``GeometryWorkPolicy``, or ``maximum_cells`` is not an integer.
    ValueError
        ``maximum_cells`` is below one, the domains differ, a custom hook returns no finite
        nonnegative real scalar, or the pair mixes corner and other geometry or holds an
        unsupported region.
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
    """Return :func:`geometry_change` as evidence that records an unavailable comparison.

    A :class:`GeometryUnavailableError` becomes a record with ``change=None`` and the status
    of the error; it cannot support convergence. The regions stay usable for membership and
    sampling. Validation errors still raise, as in :func:`geometry_change`.

    Parameters
    ----------
    prior, current : CandidateRegion
        Regions with identical declared domains.
    policy : GeometryWorkPolicy, default=GeometryWorkPolicy()
        Limits of :func:`geometry_change`.

    Returns
    -------
    GeometryEvidence
        Change, completion flag, and status.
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
    """Return whether a proof shows that every member of ``proposed`` lies in ``container``.

    The module docstring states the proofs. Two box-kind regions compare their rounded
    endpoints without a tolerance. Convex geometry allows ``policy.linear_program_tolerance``
    per vertex. The same object as ``container`` is contained without a proof. Empty proposed
    convex geometry is contained in any convex container, and a nonempty one is not contained
    in an empty container.

    Parameters
    ----------
    proposed, container : CandidateRegion
        Proposed region and its container. Different declared domains return False. A custom
        ``proposed`` can provide an ``is_geometry_subset_of(container, policy=policy)`` hook
        (see :class:`~designoptpy.sso.regions.base.GeometryComparable`).
    policy : GeometryWorkPolicy, default=GeometryWorkPolicy()
        Work limits, rounding, and linear-program tolerance. The linear-program cap counts one
        program per proposed vertex, also a vertex that the container shares.
    maximum_cells : int or None, default=None
        Positive override of ``policy.maximum_cells``: the cap on the corner partition points
        and on the corners of a box tested against convex geometry. ``None`` keeps the policy
        value.

    Returns
    -------
    bool
        True when the containment is proved. False when the domains differ or the check finds
        a member of ``proposed`` outside ``container``.

    Raises
    ------
    GeometryUnavailableError
        A work limit, the arithmetic, or a positive configured membership tolerance prevents
        the proof.
    TypeError
        ``policy`` is not a ``GeometryWorkPolicy``, ``maximum_cells`` is not an integer, or a
        custom hook does not return a Boolean.
    ValueError
        ``maximum_cells`` is below one, or the pair mixes corner and other geometry or holds
        an unsupported region.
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
