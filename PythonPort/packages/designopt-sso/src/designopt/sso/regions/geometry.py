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
from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from designopt.core.arrays import FloatArray, as_float_array

from .._geometry_policy import GeometryEvidence as GeometryEvidence
from .._geometry_policy import GeometryUnavailableError as GeometryUnavailableError
from .._geometry_policy import GeometryWorkPolicy as GeometryWorkPolicy
from .base import CandidateRegion, GeometryComparable, _positive_integer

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
    from .bounding_box import BoundingBoxRegion
    from .convex_hull import ConvexHullRegion
    from .corner import CornerRemovalRegion
    from .planar import PlanarRegion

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
    """
    box = region.sampling_box
    domain = region.bounds
    lower, upper = domain.unit_coordinates(box.as_array())
    cuts = region.cuts  # type: ignore[attr-defined]
    cut_coordinates = (
        domain.unit_coordinates(np.vstack([cut.anchor for cut in cuts]))
        if cuts
        else np.empty((0, domain.dimension))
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
        for d in range(domain.dimension)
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
    indices = list(product(*(range(size) for size in shape)))
    centers = np.asarray(
        [
            [(axes[d][i] + axes[d][min(i + 1, axes[d].size - 1)]) / 2 for d, i in enumerate(index)]
            for index in indices
        ]
    )
    physical = domain.interpolate(centers)
    occupied = region.classify(physical).is_inside.reshape(shape)
    faces: list[np.ndarray] = []
    for index in indices:
        if not occupied[index]:
            continue
        for axis in range(domain.dimension):
            other = [d for d in range(domain.dimension) if d != axis]
            for side in (0, 1):
                neighbor = list(index)
                neighbor[axis] += -1 if side == 0 else 1
                if 0 <= neighbor[axis] < shape[axis] and occupied[tuple(neighbor)]:
                    continue
                plane = axes[axis][min(index[axis] + side, axes[axis].size - 1)]
                faces.append(
                    np.r_[
                        axis,
                        plane,
                        [axes[d][index[d]] for d in other],
                        [axes[d][min(index[d] + 1, axes[d].size - 1)] for d in other],
                    ]
                )
    # Cell interiors do not represent isolated boundary sets. Include maximal
    # retained faces, edges, and points; pieces that immediately contain them identify
    # pieces already represented by full-dimensional exposed faces.
    strata_indices = list(product(*(range(size) for size in strata_shape)))
    strata_points = np.asarray(
        [[strata_axes[d][i] for d, i in enumerate(index)] for index in strata_indices]
    )
    strata_inside = region.classify(domain.interpolate(strata_points)).is_inside.reshape(
        strata_shape
    )
    for index in strata_indices:
        fixed = [d for d, i in enumerate(index) if i % 2 == 0]
        if not fixed or not strata_inside[index]:
            continue
        covered = False
        for axis in fixed:
            for step in (-1, 1):
                neighbor = list(index)
                neighbor[axis] += step
                if 0 <= neighbor[axis] < strata_shape[axis] and strata_inside[tuple(neighbor)]:
                    covered = True
                    break
            if covered:
                break
        if covered:
            continue
        axis = fixed[0]
        other = [d for d in range(domain.dimension) if d != axis]
        lows = [strata_axes[d][i - 1] if i % 2 else strata_axes[d][i] for d, i in enumerate(index)]
        highs = [strata_axes[d][i + 1] if i % 2 else strata_axes[d][i] for d, i in enumerate(index)]
        faces.append(
            np.r_[
                axis,
                strata_axes[axis][index[axis]],
                [lows[d] for d in other],
                [highs[d] for d in other],
            ]
        )
    width = 2 * domain.dimension
    rows = _sorted_rows(np.asarray(faces).reshape(-1, width))
    changed = True
    while changed:
        changed = False
        for coordinate in range(domain.dimension - 1):
            for i in range(rows.shape[0]):
                if changed:
                    break
                for j in range(i + 1, rows.shape[0]):
                    lo, hi = 2 + coordinate, 2 + domain.dimension - 1 + coordinate
                    mask = np.ones(width, dtype=bool)
                    mask[[lo, hi]] = False
                    if not np.array_equal(rows[i, mask], rows[j, mask]):
                        continue
                    if rows[i, hi] == rows[j, lo] or rows[j, hi] == rows[i, lo]:
                        merged = rows[i].copy()
                        merged[lo] = min(rows[i, lo], rows[j, lo])
                        merged[hi] = max(rows[i, hi], rows[j, hi])
                        rows = _sorted_rows(np.vstack((np.delete(rows, [i, j], axis=0), merged)))
                        changed = True
                        break
            if changed:
                break
    return rows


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
        tolerance cannot be certified from nominal geometry.
    ValueError
        The region representation is unsupported.

    Notes
    -----
    Convex sets are determined by their vertices. Redundant points can be removed without
    changing the represented set. An unfitted hull uses its initial proposal box.
    """
    from .bounding_box import BoundingBoxRegion
    from .convex_hull import ConvexHullRegion
    from .planar import PlanarRegion

    if isinstance(region, BoundingBoxRegion):
        box = region.box or region.bounds
        if 2**box.dimension > maximum_cells:
            raise GeometryUnavailableError("geometry exceeds maximum_cells", status="work-limit")
        points = np.asarray(list(product(*zip(box.lower, box.upper, strict=True))))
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
                normalized = normalized[ConvexHull(reduced).vertices]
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
    from .corner import CornerRemovalRegion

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
        boxes = []
        for face in geometry:
            axis = int(face[0])
            other = [d for d in range(region.bounds.dimension) if d != axis]
            lo = np.empty(region.bounds.dimension)
            hi = np.empty(region.bounds.dimension)
            lo[axis] = hi[axis] = face[1]
            lo[other], hi[other] = (
                face[2 : region.bounds.dimension + 1],
                face[region.bounds.dimension + 1 :],
            )
            boxes.append(np.vstack((lo, hi)))
        endpoints = np.r_[
            np.min([box[0] for box in boxes], axis=0), np.max([box[1] for box in boxes], axis=0)
        ]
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
    The caller admits the total solver and array work before this helper starts.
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
    """Require convex proof work to fit the caller's optional limits.

    Parameters
    ----------
    source, target : FloatArray
        Normalized boundary matrices with one vertex per row.
    policy : GeometryWorkPolicy
        Optional linear-program count and owned numeric-array limits.
    symmetric : bool
        Count both directions when calculating a symmetric set change.

    Raises
    ------
    GeometryUnavailableError
        The planned solves or numeric arrays exceed an explicit work limit.

    Each source vertex needs one linear program. Each target vertex adds one
    convex weight. The array estimate includes stacked inequality construction,
    objectives, equality rows, and query vectors. SciPy workspace is excluded.
    """
    if not source.shape[0] or not target.shape[0]:
        return
    solves = source.shape[0] + (target.shape[0] if symmetric else 0)
    target_count = max(source.shape[0], target.shape[0]) if symmetric else target.shape[0]
    dimension = source.shape[1]
    numeric_bytes = (
        4 * dimension * (target_count + 1) + 3 * (target_count + 1) + 4 * dimension
    ) * 8
    if policy.maximum_linear_programs is not None and solves > policy.maximum_linear_programs:
        raise GeometryUnavailableError(
            "convex comparison exceeds maximum_linear_programs", status="work-limit"
        )
    if policy.maximum_work_bytes is not None and numeric_bytes > policy.maximum_work_bytes:
        raise GeometryUnavailableError(
            "convex comparison exceeds maximum_work_bytes", status="work-limit"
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
    Optional linear-program and numeric-array limits apply to the whole comparison.

    Parameters
    ----------
    prior, current : CandidateRegion
        Candidates with identical declared domains. Custom prior geometry can provide
        a ``geometry_change`` hook receiving the current region and policy.
    policy : GeometryWorkPolicy
        Reconstruction, linear-program count, and owned-array limits.
        Optional count and byte limits default to unrestricted.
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
    from .bounding_box import BoundingBoxRegion
    from .corner import CornerRemovalRegion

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
        Reconstruction, linear-program count, and owned-array limits.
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
    from .corner import CornerRemovalRegion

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
        domain = proposed.bounds
        axes = []
        for dimension in range(domain.dimension):
            knots = np.unique(
                np.r_[
                    domain.lower[dimension],
                    domain.upper[dimension],
                    proposed.sampling_box.as_array()[:, dimension],
                    container.sampling_box.as_array()[:, dimension],
                    [
                        cut.anchor[dimension]
                        for cut in (*proposed.cuts, *container.cuts)
                        if domain.lower[dimension] < cut.anchor[dimension] < domain.upper[dimension]
                    ],
                ]
            )
            axes.append(np.sort(np.r_[knots, knots[:-1] / 2.0 + knots[1:] / 2.0]))
        if int(np.prod([axis.size for axis in axes], dtype=object)) > maximum_cells:
            raise GeometryUnavailableError(
                "trimmer geometry exceeds maximum_cells", status="work-limit"
            )
        points = np.asarray(list(product(*axes)))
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
