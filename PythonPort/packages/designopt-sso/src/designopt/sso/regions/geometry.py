"""Compare candidate geometry and construct repeatable keys for ties.

Coordinates are normalized to their declared design domains. Convex comparisons use boundary
vertices and bounded optimization.
Corner comparisons use exposed rectangular faces or partition cells.
Work limits prevent unbounded geometry enumeration. Unsupported comparisons raise an error instead
of certifying a result.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError

from designopt.core.arrays import FloatArray, as_float_array

from .._geometry_policy import GeometryEvidence as GeometryEvidence
from .._geometry_policy import GeometryUnavailableError as GeometryUnavailableError
from .._geometry_policy import GeometryWorkPolicy as GeometryWorkPolicy
from .base import CandidateRegion, GeometryComparable, _positive_integer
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

    Raises
    ------
    TypeError
        A custom region lacks a canonical key, change or containment hook.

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
    """Resolve the shared geometry policy or an explicit single-operation cap."""
    if not isinstance(policy, GeometryWorkPolicy):
        raise TypeError("policy must be GeometryWorkPolicy")
    return (
        policy
        if maximum_cells is None
        else replace(policy, maximum_cells=_positive_integer(maximum_cells, "maximum_cells"))
    )


def _sorted_rows(values: FloatArray) -> FloatArray:
    """Return unique rows in canonical lexicographic coordinate order."""
    return np.unique(np.round(values, 12), axis=0)


def _grid_rows(axes: tuple[np.ndarray, ...]) -> np.ndarray:
    """Return every combination of one value per axis, one combination per row.

    Rows follow ``itertools.product`` order: the last axis changes fastest.
    The result has shape ``(prod(axis sizes), len(axes))`` and the dtype of the axis values.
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


def _corner_faces(region: CandidateRegion, maximum_cells: int) -> FloatArray:
    """Represent a rectilinear region by merged, exposed coordinate faces.

    A face row contains its axis, normalized plane coordinate, and normalized
    lower/upper coordinates in the other axes. Grid work is checked before
    allocation. Coplanar neighboring rectangles are merged in axis order.

    Parameters
    ----------
    region : CandidateRegion
        Corner-removal region with an axis-aligned proposal box.
    maximum_cells : int
        Positive cap on cell interiors plus boundary partition points.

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
    including isolated retained faces, edges, and points. Merged rows use twelve decimal places.

    The merge joins faces along the in-plane coordinates in order, with one sort-and-sweep
    pass per coordinate (:func:`_merge_touching_faces`). Before its pass, each limit of a
    coordinate is one partition interval or one partition knot, so the limits on one line
    do not overlap. A pass forms unions of rows with equal limits in every earlier coordinate.
    If two unions touched in an earlier coordinate, their source rows at the start of the
    merged interval would also touch there, and the earlier pass would have joined them.
    One pass per coordinate therefore gives the same rows as repeated pairwise merging that
    always joins the first touching pair in the lowest coordinate. Each pass costs one sort,
    ``O(F log F)`` for ``F`` face rows. Limits are compared after twelve-decimal rounding.
    """
    box = region.sampling_box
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
    occupied = region.classify(domain.interpolate(centers)).is_inside.reshape(shape)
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
    strata_inside = region.classify(domain.interpolate(strata_points)).is_inside.reshape(
        strata_shape
    )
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
    rows = _sorted_rows(np.vstack(faces).reshape(-1, 2 * dimension))
    for coordinate in range(dimension - 1):
        rows = _merge_touching_faces(rows, coordinate)
    return _sorted_rows(rows)


def _convex_vertices(region: CandidateRegion, maximum_cells: int) -> FloatArray:
    """Return canonical normalized boundary vertices for convex candidates.

    Parameters
    ----------
    region : CandidateRegion
        Box, fitted hull, or planar candidate.
    maximum_cells : int
        Positive cap on box vertices or planar intersection candidates.
        Stored fitted-hull vertices do not require enumeration.

    Returns
    -------
    FloatArray
        Distinct boundary rows in domain unit coordinates, rounded to twelve decimal places.
        Empty rows describe completed empty geometry.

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
    changing the represented set. An unfitted hull uses its initial proposal box.
    The rank check uses NumPy's singular-value tolerance. Qhull, the convex-hull library that
    SciPy calls, uses its own roundoff estimate. A nearly flat vertex set can pass the rank
    check and still make Qhull report a flat initial simplex. The canonical vertex set is then
    not established, so the comparison reports unavailable geometry instead of a key or a change.
    """
    if isinstance(region, BoundingBoxRegion):
        box = region.box or region.bounds
        if 2**box.dimension > maximum_cells:
            raise GeometryUnavailableError("geometry exceeds maximum_cells", status="work-limit")
        points = _grid_rows(
            tuple(np.array(pair) for pair in zip(box.lower, box.upper, strict=True))
        )
    elif isinstance(region, ConvexHullRegion):
        vertices = region.vertices
        if vertices is None:
            return _convex_vertices(
                BoundingBoxRegion(region.bounds, region.sampling_box), maximum_cells
            )
        if region.classification_tolerance is not None and region.classification_tolerance > 0.0:
            raise GeometryUnavailableError(
                "configured membership tolerance cannot be certified from nominal hull vertices",
                status="membership-tolerance",
            )
        points = vertices
    elif isinstance(region, PlanarRegion):
        if region.cuts and region.tolerance is not None and region.tolerance > 0.0:
            raise GeometryUnavailableError(
                "configured membership tolerance cannot be certified from nominal planar geometry",
                status="membership-tolerance",
            )
        if region.definition is None:
            envelope = region.sampling_box
            region = replace(
                region.generated(np.vstack((envelope.lower, envelope.upper)), region.cuts),
                sampling_bounds=envelope,
            )
        points, _, _ = region.convex_hull(maximum_candidates=maximum_cells)
    else:
        raise ValueError("unsupported candidate geometry comparison")
    normalized = region.bounds.unit_coordinates(points)
    if np.any(~np.isfinite(normalized)):
        raise GeometryUnavailableError(
            "normalized candidate geometry is unavailable", status="arithmetic-unavailable"
        )
    if normalized.shape[0] > normalized.shape[1] and normalized.shape[1] > 1:
        span = np.ptp(normalized, axis=0)
        active = span > 1e-12
        if np.count_nonzero(active) > 1:
            reduced = normalized[:, active]
            if np.linalg.matrix_rank(reduced - reduced[0]) == reduced.shape[1]:
                try:
                    hull = ConvexHull(reduced)
                except QhullError as error:
                    raise GeometryUnavailableError(
                        "candidate hull arithmetic is unavailable",
                        status="arithmetic-unavailable",
                    ) from error
                normalized = normalized[hull.vertices]
    return _sorted_rows(normalized)


def geometry_key(
    region: CandidateRegion,
    *,
    policy: GeometryWorkPolicy = _DEFAULT_GEOMETRY_WORK,
    maximum_cells: int | None = None,
) -> tuple[float, ...]:
    """Return the geometry tie key in normalized declared-variable order.

    Each lower endpoint immediately precedes its upper endpoint in declared
    variable order, followed by sorted convex boundary vertices or canonical
    merged rectilinear faces. Built-in boundary coordinates are rounded to
    twelve decimal places in normalized domain coordinates. Smaller keys win exact
    objective ties. Redundant cuts and evidence rows do not change the key.
    Explicit positive membership tolerance on cut or fitted-hull geometry raises
    GeometryUnavailableError. Nominal vertices cannot certify its accepted set.

    Parameters
    ----------
    region : CandidateRegion
        Built-in candidate or custom region with a ``geometry_key`` hook.
    policy : GeometryWorkPolicy
        Reconstruction limits forwarded to custom hooks.
    maximum_cells : int or None
        Optional positive override for this operation's reconstruction cap.

    Returns
    -------
    tuple of float
        Canonical endpoints and boundary coordinates. Completed empty built-in geometry uses
        infinite endpoints. Custom keys must be finite and include at least both endpoint vectors.

    Raises
    ------
    GeometryUnavailableError
        Reconstruction or membership-policy certification is unavailable.
    ValueError
        Inputs, a custom key, or the region representation are invalid.
    """
    policy = _work_policy(policy, maximum_cells)
    maximum_cells = policy.maximum_cells
    custom_key = getattr(region, "geometry_key", None)
    if callable(custom_key):
        values = as_float_array(custom_key(policy=policy), name="geometry_key")
        if (
            values.ndim != 1
            or values.size < 2 * region.bounds.dimension
            or np.any(~np.isfinite(values))
        ):
            raise ValueError(
                "geometry_key must return finite endpoints and canonical geometry values"
            )
        return tuple(float(value) for value in values)
    geometry = (
        _corner_faces(region, maximum_cells)
        if isinstance(region, CornerRemovalRegion)
        else _convex_vertices(region, maximum_cells)
    )
    if isinstance(region, CornerRemovalRegion) and geometry.size:
        # Expand each face row to its lower and upper corner in declared-variable order.
        dimension = region.bounds.dimension
        face_lows = np.empty((geometry.shape[0], dimension))
        face_highs = np.empty((geometry.shape[0], dimension))
        for axis in range(dimension):
            other = [d for d in range(dimension) if d != axis]
            rows = geometry[:, 0] == axis
            face_lows[rows, axis] = face_highs[rows, axis] = geometry[rows, 1]
            face_lows[np.ix_(rows, other)] = geometry[rows, 2 : dimension + 1]
            face_highs[np.ix_(rows, other)] = geometry[rows, dimension + 1 :]
        endpoints = np.r_[np.min(face_lows, axis=0), np.max(face_highs, axis=0)]
    else:
        endpoints = (
            np.r_[np.min(geometry, axis=0), np.max(geometry, axis=0)]
            if geometry.size
            else np.full(2 * region.bounds.dimension, np.inf)
        )
    endpoints = endpoints.reshape(2, region.bounds.dimension).T.ravel()
    return tuple(
        float(value) for value in np.round(np.concatenate((endpoints, geometry.ravel())), 12)
    )


def _directed_convex_distance(source: FloatArray, target: FloatArray) -> float:
    """Compute the largest source-vertex distance to a target convex set.

    Parameters
    ----------
    source, target : FloatArray
        Finite normalized vertex matrices with equal coordinate counts.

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
    The caller checks the optional solve budget before this helper starts.
    """
    if not source.size or not target.size:
        return 0.0 if source.shape == target.shape else 1.0
    n, dimension = target.shape
    matrix = np.vstack(
        (np.c_[target.T, -np.ones(dimension)], np.c_[-target.T, -np.ones(dimension)])
    )
    objective = np.r_[np.zeros(n), 1.0]
    distance = 0.0
    for point in source:
        result = linprog(
            objective,
            A_ub=matrix,
            b_ub=np.r_[point, -point],
            A_eq=np.r_[np.ones(n), 0.0][None, :],
            b_eq=[1.0],
            bounds=[(0.0, None)] * (n + 1),
            method="highs",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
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

    Raises
    ------
    GeometryUnavailableError
        The planned solves exceed ``maximum_linear_programs``.

    Each source vertex needs one linear program. A symmetric comparison also
    needs one linear program for each target vertex.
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

    Two boxes use the largest corresponding endpoint difference. Other convex
    sets use symmetric L-infinity Hausdorff distance. Two corner-removal regions
    compare canonical exposed-face arrays. Return one if their array shapes or
    face-axis columns differ. Otherwise return the largest difference between
    corresponding face coordinates. Empty matching arrays return zero.
    Unsupported analytical/custom geometry raises rather than certifying
    convergence.

    L-infinity distance uses the largest absolute coordinate difference.
    Hausdorff distance takes the largest distance from either set to its nearest
    point in the other set. The corner face rule is a representation-based
    surrogate, not an explicit connectivity test or a Hausdorff calculation.
    Matching row counts and axes do not establish matching face connections.
    Canonical corner faces and convex vertices use twelve-decimal rounding in
    normalized domain coordinates. Box-to-box comparison uses direct normalized
    endpoints without that rounding. These paths therefore differ in metric
    and precision.
    Positive configured membership tolerance on cut or fitted-hull geometry is
    unavailable. The nominal boundary does not represent that accepted set.
    The optional linear-program budget applies to the whole comparison.

    Parameters
    ----------
    prior, current : CandidateRegion
        Candidates with identical declared domains. Custom prior geometry can provide
        a ``geometry_change`` hook receiving the current region and policy.
    policy : GeometryWorkPolicy
        Reconstruction-cell and linear-program count budgets.
        The optional linear-program budget defaults to unrestricted.
    maximum_cells : int or None
        Optional positive override for the reconstruction cap.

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
    maximum_cells = policy.maximum_cells
    if not np.array_equal(prior.bounds.as_array(), current.bounds.as_array()):
        raise ValueError("geometry domains must match")
    custom_change = getattr(prior, "geometry_change", None)
    if callable(custom_change):
        value = np.asarray(custom_change(current, policy=policy))
        if value.ndim != 0 or np.iscomplexobj(value) or not np.isfinite(value) or value < 0:
            raise ValueError("geometry_change must return a finite nonnegative real scalar")
        return float(value)
    if isinstance(prior, BoundingBoxRegion) and isinstance(current, BoundingBoxRegion):
        return float(
            np.max(
                np.abs(
                    prior.bounds.unit_coordinates((prior.box or prior.bounds).as_array())
                    - prior.bounds.unit_coordinates((current.box or current.bounds).as_array())
                )
            )
        )
    if isinstance(prior, CornerRemovalRegion) and isinstance(current, CornerRemovalRegion):
        first, second = _corner_faces(prior, maximum_cells), _corner_faces(current, maximum_cells)
        if first.shape != second.shape or not np.array_equal(first[:, 0], second[:, 0]):
            return 1.0
        return float(np.max(np.abs(first[:, 1:] - second[:, 1:]))) if first.size else 0.0
    if isinstance(prior, CornerRemovalRegion) or isinstance(current, CornerRemovalRegion):
        raise ValueError("unsupported mixed candidate geometry comparison")
    first, second = _convex_vertices(prior, maximum_cells), _convex_vertices(current, maximum_cells)
    _preflight_convex_distance(first, second, policy, symmetric=True)
    return max(_directed_convex_distance(first, second), _directed_convex_distance(second, first))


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

    Convex comparisons allow the normalized linear programming (LP) feasibility tolerance of 1e-9.
    Corner comparisons check every cell and face in the common axis partition,
    within the explicit point-work cap. Mixed corner/convex containment raises an error instead of
    making an unproved containment claim.
    Positive configured membership tolerance on cut or fitted-hull geometry
    raises GeometryUnavailableError. Default and explicit zero tolerance use
    nominal geometry. Empty proposed convex geometry is contained in any
    matching-domain convex container.

    Parameters
    ----------
    proposed, container : CandidateRegion
        Proposed geometry and its containing candidate. Different declared domains return false.
        A custom proposal can supply ``is_geometry_subset_of(container, policy=policy)``.
    policy : GeometryWorkPolicy
        Reconstruction-cell and linear-program count budgets.
    maximum_cells : int or None
        Optional positive override for partition or reconstruction work.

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
    maximum_cells = policy.maximum_cells
    if not np.array_equal(proposed.bounds.as_array(), container.bounds.as_array()):
        return False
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
            np.vstack((proposed.sampling_box.as_array(), container.sampling_box.as_array())),
        )
        if int(np.prod([axis.size for axis in axes], dtype=object)) > maximum_cells:
            raise GeometryUnavailableError(
                "trimmer geometry exceeds maximum_cells", status="work-limit"
            )
        points = _grid_rows(tuple(axes))
        return not bool(
            np.any(proposed.classify(points).is_inside & ~container.classify(points).is_inside)
        )
    if isinstance(proposed, CornerRemovalRegion) or isinstance(container, CornerRemovalRegion):
        raise ValueError("unsupported mixed trimmer geometry containment")
    source = _convex_vertices(proposed, maximum_cells)
    target = _convex_vertices(container, maximum_cells)
    if not source.shape[0]:
        return True
    if not target.shape[0]:
        return False
    _preflight_convex_distance(source, target, policy, symmetric=False)
    return _directed_convex_distance(source, target) <= 1e-9
