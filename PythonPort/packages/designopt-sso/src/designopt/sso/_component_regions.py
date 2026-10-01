"""Region construction, mutation, measurement, and shape sampling for component SSO.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np

from .models import (
    BoolArray,
    Box,
    CandidateRegionConstructor,
    ComponentSamplingStrategy,
    ComponentSsoOptions,
    FloatArray,
    ShapeType,
    coerce_box,
)
from .regions import (
    BoundingBoxRegion,
    CandidateRegion,
    ComponentLayout,
    ConvexHullRegion,
    CornerCut,
    CornerRemovalRegion,
    PlanarCut,
    PlanarRegion,
    RegionDefinition,
    sample_individual_feasible,
)
from .regions.base import _points


def candidate_cut_method(
    region: CandidateRegion,
    remove: FloatArray,
    keep: FloatArray,
    slack: float,
    *,
    reference_designs: str = "keep",
    trimming_slack: float | None = None,
    consider_only_keep_in_slack: bool = True,
    normalize_variables: bool = True,
    tolerance: float | None = None,
    corners_to_test: str = "all",
    use_3d_operations: bool = False,
) -> Sequence[PlanarCut | CornerCut]:
    """Generate region-specific cuts for one rejected component point.

    ``remove`` has shape ``(component_dimension,)`` and ``keep`` has shape
    ``(n_keep, component_dimension)``.  Planar regions delegate to
    :func:`planar_trimming_candidates`, corner-removal regions delegate to
    :func:`corner_removal_candidates`, and unsupported region types return an
    empty sequence.

    Parameters
    ----------
    region : CandidateRegion
        Candidate region to query or update.
    remove : FloatArray
        Component design point(s) to remove during cut construction.
    keep : FloatArray
        Component design point(s) to keep during cut construction.
    slack : float
        Interpolation fraction between rejected and retained boundary evidence.
    reference_designs : str
        Design-variable values in the package's sample-major convention for reference designs.
    trimming_slack : float | None
        Fractional cut interpolation between rejected and retained evidence.
    consider_only_keep_in_slack : bool
        If true, only retained rows limit how far a candidate cut moves away
        from ``remove``; otherwise every row on the retained side may limit it.
    normalize_variables : bool
        If true, scale variables by their observed spans when constructing
        planar normals or corner distances.
    tolerance : float | None
        Nonnegative numerical tolerance; ``None`` selects a scale-aware default.
    corners_to_test : str
        Corner enumeration mode forwarded to corner-removal candidate generation.
    use_3d_operations : bool
        Whether to use the specialized three-dimensional cut implementation.

    Returns
    -------
    Sequence[PlanarCut | CornerCut]
        Candidate cuts proposed by the selected region-specific method.
    """

    effective_slack = slack if trimming_slack is None else trimming_slack
    points = np.vstack((np.asarray(remove, dtype=float), np.asarray(keep, dtype=float)))
    is_keep = np.arange(points.shape[0]) > 0
    if isinstance(region, PlanarRegion):
        _, planar_cuts = planar_trimming_candidates(
            points,
            0,
            is_keep,
            reference_designs=reference_designs,
            trimming_slack=effective_slack,
            consider_only_keep_in_slack=consider_only_keep_in_slack,
            normalize_variables=normalize_variables,
            tolerance=tolerance,
        )
        return planar_cuts
    if isinstance(region, BoundingBoxRegion):
        cuts = []
        for axis in range(region.bounds.dimension):
            for sign in (-1.0, 1.0):
                retained = keep[:, axis]
                eligible = retained[sign * (retained - remove[axis]) > 0]
                if not eligible.size:
                    continue
                closest = eligible[np.argmin(np.abs(eligible - remove[axis]))]
                anchor = np.asarray(remove).copy()
                anchor[axis] = effective_slack * remove[axis] + (1 - effective_slack) * closest
                normal = np.zeros(region.bounds.dimension)
                normal[axis] = sign
                cuts.append(PlanarCut(anchor, normal, np.ones(region.bounds.dimension)))
        return tuple(cuts)
    if isinstance(region, ConvexHullRegion):
        return planar_cut_candidates(remove, keep, slack=effective_slack)
    if isinstance(region, CornerRemovalRegion):
        _, corner_cuts = corner_removal_candidates(
            points,
            0,
            is_keep,
            corners_to_test=corners_to_test,
            trimming_slack=effective_slack,
            consider_only_keep_in_slack=consider_only_keep_in_slack,
            normalize_variables=normalize_variables,
            use_vectorized_operations=use_3d_operations,
        )
        return corner_cuts
    return ()


def planar_cut_candidates(
    remove: object,
    keep: object,
    *,
    slack: float = 0.5,
) -> tuple[PlanarCut, ...]:
    """Construct separating planes from a rejected point toward retained references.

    Parameters
    ----------
    remove : object
        Component design point(s) to remove during cut construction.
    keep : object
        Component design point(s) to keep during cut construction.
    slack : float
        Interpolation fraction between rejected and retained boundary evidence.

    Returns
    -------
    tuple[PlanarCut, ...]
        Candidate separating half-spaces. Costs are assigned independently by
        the configured cut-ranking strategy.
    """

    rejected = np.asarray(remove, dtype=float)
    retained = np.asarray(keep, dtype=float)
    if rejected.ndim != 1 or retained.ndim != 2 or retained.shape[1] != rejected.size:
        raise ValueError("remove/keep dimensions differ")
    if not 0 <= slack <= 1:
        raise ValueError("slack must lie in [0, 1]")
    if retained.shape[0] == 0:
        return ()
    center = np.mean(retained, axis=0)
    references = np.vstack((retained, center[None, :]))
    scale = np.ptp(retained, axis=0)
    scale = np.where(scale > np.finfo(float).eps, scale, 1.0)
    cuts: list[PlanarCut] = []
    for reference in references:
        normal = reference - rejected
        if np.linalg.norm(normal / scale) <= np.finfo(float).eps:
            continue
        anchor = rejected * slack + reference * (1 - slack)
        cuts.append(PlanarCut(anchor, normal, scale))
    return tuple(cuts)


def corner_cut_candidates(
    remove: object,
    keep: object,
    *,
    away_only: bool = True,
    slack: float = 0.5,
) -> tuple[CornerCut, ...]:
    """Construct corner-orthant cuts anchored between reject and keep center.

    Parameters
    ----------
    remove : object
        Component design point(s) to remove during cut construction.
    keep : object
        Component design point(s) to keep during cut construction.
    away_only : bool
        If true, generate only the corner directed away from the retained-row
        centroid; otherwise enumerate every orthant direction.
    slack : float
        Interpolation fraction between rejected and retained boundary evidence.

    Returns
    -------
    tuple[CornerCut, ...]
        Candidate removed orthants. Costs are assigned independently by the
        configured cut-ranking strategy.
    """

    rejected = np.asarray(remove, dtype=float)
    retained = np.asarray(keep, dtype=float)
    if rejected.ndim != 1 or retained.ndim != 2 or retained.shape[1] != rejected.size:
        raise ValueError("remove/keep dimensions differ")
    if retained.shape[0] == 0:
        return ()
    center = np.mean(retained, axis=0)
    anchor = rejected * slack + center * (1 - slack)
    directions: tuple[BoolArray, ...]
    if away_only:
        directions = (rejected >= center,)
    else:
        from .regions import all_corner_directions

        directions = all_corner_directions(rejected.size)
    return tuple(CornerCut(anchor, direction) for direction in directions)


def planar_trimming_candidates(
    samples: object,
    remove_index: int,
    is_keep: object,
    *,
    reference_designs: str = "keep",
    trimming_slack: float = 0.5,
    consider_only_keep_in_slack: bool = True,
    normalize_variables: bool = True,
    tolerance: float | None = None,
) -> tuple[BoolArray, tuple[PlanarCut, ...]]:
    """Return planar removal masks and definitions with every trimming option.

    Parameters
    ----------
    samples : object
        Sample-major values; the leading dimension indexes samples.
    remove_index : int
        Zero-based selector into the corresponding array or component sequence.
    is_keep : object
        Boolean mask with one entry per sample; true rows must be retained.
    reference_designs : str
        Design-variable values in the package's sample-major convention for reference designs.
    trimming_slack : float
        Fractional cut interpolation between rejected and retained evidence.
    consider_only_keep_in_slack : bool
        If true, only rows selected by ``is_keep`` limit plane displacement;
        otherwise every row on the retained side may limit it.
    normalize_variables : bool
        If true, divide planar distances by the retained rows' per-variable
        spans before constructing and positioning the cuts.
    tolerance : float | None
        Nonnegative numerical tolerance; ``None`` selects a scale-aware default.

    Returns
    -------
    tuple[BoolArray, tuple[PlanarCut, ...]]
        Per-row removal masks in cut order, and the corresponding planar cuts.
    """

    points = np.asarray(samples, dtype=float)
    keep = np.asarray(is_keep, dtype=bool).reshape(-1)
    if points.ndim != 2 or points.shape[0] == 0 or np.any(~np.isfinite(points)):
        raise ValueError("samples must be a nonempty finite matrix")
    if keep.shape != (points.shape[0],) or not np.any(keep):
        raise ValueError("is_keep must select at least one sample")
    if (
        not isinstance(remove_index, int)
        or isinstance(remove_index, bool)
        or remove_index < 0
        or remove_index >= points.shape[0]
    ):
        raise ValueError("remove_index is outside the sample rows")
    if not 0 <= trimming_slack <= 1:
        raise ValueError("trimming_slack must lie in [0, 1]")
    if not isinstance(consider_only_keep_in_slack, bool) or not isinstance(
        normalize_variables, bool
    ):
        raise TypeError("slack and normalization switches must be bool")

    retained = points[keep]
    scale = np.ptp(retained, axis=0) if normalize_variables else np.ones(points.shape[1])
    scale = np.where(scale > np.finfo(float).eps, scale, 1.0)
    mode = reference_designs.casefold().replace("_", "-")
    if mode == "all":
        references = np.delete(points, remove_index, axis=0)
    elif mode == "keep":
        references = retained
    elif mode in {"boundary", "boundary-center"}:
        boundary = np.unique(
            np.concatenate((np.argmin(retained, axis=0), np.argmax(retained, axis=0)))
        )
        references = retained[boundary]
    elif mode == "center":
        references = np.empty((0, points.shape[1]))
    else:
        raise ValueError(
            "reference_designs must be all, keep, boundary, boundary-center, or center"
        )
    references = np.vstack((references, np.mean(retained, axis=0)))
    remove = points[remove_index]
    normals = (references - remove) / scale
    norms = np.linalg.norm(normals, axis=1)
    normals = normals[norms > np.finfo(float).eps]
    norms = norms[norms > np.finfo(float).eps]
    normals = normals / norms[:, None]
    if points.shape[1] == 1:
        normals = np.unique(np.sign(normals), axis=0)
    if normals.shape[0] == 0:
        return np.empty((points.shape[0], 0), dtype=bool), ()

    distance = (remove - points) / scale
    dot_product = distance @ normals.T
    if tolerance is None:
        maximum = float(np.max(np.abs(distance))) if distance.size else 0.0
        offset = 10 * abs(float(np.spacing(maximum)))
    else:
        offset = float(tolerance)
        if not np.isfinite(offset):
            raise ValueError("tolerance must be finite or None")
    dot_product -= offset
    anchors = np.broadcast_to(remove, (normals.shape[0], remove.size)).copy()
    if trimming_slack < 1:
        allowed = dot_product <= 0
        if consider_only_keep_in_slack:
            allowed &= keep[:, None]
        allowed_distance = np.where(allowed, -dot_product, np.inf)
        slack_per_plane = np.min(allowed_distance, axis=0)
        slack_per_plane = np.where(np.isfinite(slack_per_plane), slack_per_plane, 0.0)
        displacement = (1 - trimming_slack) * slack_per_plane
        dot_product += displacement
        anchors += normals * displacement[:, None] * scale
    cuts = tuple(
        PlanarCut(anchor, normal, scale) for anchor, normal in zip(anchors, normals, strict=True)
    )
    return np.asarray(dot_product > 0, dtype=bool), cuts


def corner_removal_candidates(
    samples: object,
    remove_index: int,
    is_keep: object,
    *,
    corners_to_test: str = "all",
    trimming_slack: float = 0.5,
    consider_only_keep_in_slack: bool = True,
    normalize_variables: bool = True,
    use_vectorized_operations: bool = True,
) -> tuple[BoolArray, tuple[CornerCut, ...]]:
    """Return corner-removal masks and anchors with every trimming option.

    Parameters
    ----------
    samples : object
        Sample-major values; the leading dimension indexes samples.
    remove_index : int
        Zero-based selector into the corresponding array or component sequence.
    is_keep : object
        Boolean mask with one entry per sample; true rows must be retained.
    corners_to_test : str
        Corner enumeration mode, such as testing all corners or a restricted subset.
    trimming_slack : float
        Fractional cut interpolation between rejected and retained evidence.
    consider_only_keep_in_slack : bool
        If true, only rows selected by ``is_keep`` limit corner displacement;
        otherwise every row outside a proposed corner may limit it.
    normalize_variables : bool
        If true, divide corner distances by each variable's full sample span
        when determining limiting dimensions and slack.
    use_vectorized_operations : bool
        Whether to classify all candidate corners in one vectorized operation.

    Returns
    -------
    tuple[BoolArray, tuple[CornerCut, ...]]
        Per-corner removal mask and the corresponding corner cuts.
    """

    points = np.asarray(samples, dtype=float)
    keep = np.asarray(is_keep, dtype=bool).reshape(-1)
    if points.ndim != 2 or points.shape[0] == 0 or np.any(~np.isfinite(points)):
        raise ValueError("samples must be a nonempty finite matrix")
    if keep.shape != (points.shape[0],) or not np.any(keep):
        raise ValueError("is_keep must select at least one sample")
    if (
        not isinstance(remove_index, int)
        or isinstance(remove_index, bool)
        or remove_index < 0
        or remove_index >= points.shape[0]
    ):
        raise ValueError("remove_index is outside the sample rows")
    if not 0 <= trimming_slack <= 1:
        raise ValueError("trimming_slack must lie in [0, 1]")
    if not all(
        isinstance(value, bool)
        for value in (
            consider_only_keep_in_slack,
            normalize_variables,
            use_vectorized_operations,
        )
    ):
        raise TypeError("corner trimming switches must be bool")

    remove = points[remove_index]
    mode = corners_to_test.casefold().replace("_", "-")
    if mode == "all":
        from .regions import all_corner_directions

        if 2 ** points.shape[1] * points.shape[0] * max(points.shape[1], 2) * 8 > 256 * 1024**2:
            raise ValueError("corners_to_test='all' exceeds the 256 MiB work budget; use 'away'")
        directions = np.asarray(all_corner_directions(points.shape[1]), dtype=bool)
    elif mode == "away":
        directions = (remove >= np.mean(points[keep], axis=0))[None, :]
    else:
        raise ValueError("corners_to_test must be all or away")
    sign = np.where(directions, -1.0, 1.0)
    lower = np.min(points, axis=0)
    upper = np.max(points, axis=0)
    scale = upper - lower if normalize_variables else np.ones(points.shape[1])
    scale = np.where(scale > np.finfo(float).eps, scale, 1.0)
    anchors = np.broadcast_to(remove, directions.shape).copy()

    def distances(current_anchors: FloatArray) -> tuple[FloatArray, np.ndarray]:
        """Return cut distances and their limiting dimensions.

        Parameters
        ----------
        current_anchors : FloatArray
            Row-aligned collection of current anchors.

        Returns
        -------
        tuple[FloatArray, np.ndarray]
            Per-sample/cut distances and limiting-dimension indices.
        """
        if not use_vectorized_operations:
            distances_by_cut = []
            dimensions_by_cut = []
            for anchor, cut_sign in zip(current_anchors, sign, strict=True):
                per_cut = (points - anchor) * cut_sign / scale
                distances_by_cut.append(np.max(per_cut, axis=1))
                dimensions_by_cut.append(np.argmax(per_cut, axis=1))
            return np.column_stack(distances_by_cut), np.column_stack(dimensions_by_cut)
        per_dimension = (
            (points[:, None, :] - current_anchors[None, :, :])
            * sign[None, :, :]
            / scale[None, None, :]
        )
        return np.max(per_dimension, axis=2), np.argmax(per_dimension, axis=2)

    maximum_distance, limiting_dimension = distances(anchors)
    if trimming_slack < 1:
        slack_to_bound = (upper - remove) * (sign > 0) + (remove - lower) * (sign < 0)
        allowed_sample = maximum_distance >= 0
        if consider_only_keep_in_slack:
            allowed_sample &= keep[:, None]
        allowed_slack = np.empty(directions.shape, dtype=float)
        for candidate in range(directions.shape[0]):
            for dimension in range(points.shape[1]):
                relevant = allowed_sample[:, candidate] & (
                    limiting_dimension[:, candidate] == dimension
                )
                available = (
                    float(np.min(maximum_distance[relevant, candidate])) * scale[dimension]
                    if np.any(relevant)
                    else np.inf
                )
                allowed_slack[candidate, dimension] = min(
                    available,
                    slack_to_bound[candidate, dimension],
                )
        allowed_slack = np.where(np.isfinite(allowed_slack), allowed_slack, 0.0)
        anchors = remove + (1 - trimming_slack) * allowed_slack * sign
        maximum_distance, _ = distances(anchors)
    cuts = tuple(
        CornerCut(anchor, direction) for anchor, direction in zip(anchors, directions, strict=True)
    )
    return np.asarray(maximum_distance < 0, dtype=bool), cuts


def _append_cuts(
    region: CandidateRegion,
    cuts: Sequence[PlanarCut | CornerCut],
    definition: RegionDefinition,
    *,
    prune_redundant: bool = True,
    detailed_redundancy: bool = True,
) -> CandidateRegion | None:
    """Append type-compatible cuts to a region, or return ``None``."""
    if not cuts:
        return None
    if isinstance(region, PlanarRegion) and all(isinstance(cut, PlanarCut) for cut in cuts):
        return region.updated(
            tuple(cuts),  # type: ignore[arg-type]
            definition,
            prune_redundant=prune_redundant,
            detailed_redundancy=detailed_redundancy,
        )
    if isinstance(region, CornerRemovalRegion) and all(isinstance(cut, CornerCut) for cut in cuts):
        return region.updated(
            tuple(cuts),  # type: ignore[arg-type]
            definition,
            prune_redundant=prune_redundant,
        )
    if isinstance(region, BoundingBoxRegion) and all(isinstance(cut, PlanarCut) for cut in cuts):
        box = region.box or region.bounds
        lower, upper = box.lower.copy(), box.upper.copy()
        for cut in (item for item in cuts if isinstance(item, PlanarCut)):
            axes = np.flatnonzero(cut.direction)
            if axes.size != 1:
                return None
            axis = int(axes[0])
            if cut.direction[axis] > 0:
                lower[axis] = max(lower[axis], cut.anchor[axis])
            else:
                upper[axis] = min(upper[axis], cut.anchor[axis])
        if np.any(lower > upper):
            return None
        return BoundingBoxRegion(
            region.bounds, Box(lower, upper), definition, region.sampling_box_slack
        )
    if isinstance(region, ConvexHullRegion) and all(isinstance(cut, PlanarCut) for cut in cuts):
        if region.equations is None:
            return None
        existing = tuple(
            PlanarCut(
                -row[-1] * row[:-1] / (row[:-1] @ row[:-1]),
                -row[:-1],
                np.ones(region.bounds.dimension),
            )
            for row in region.equations
        )
        planar = PlanarRegion(region.bounds, sampling_bounds=region.sampling_box).generated(
            region.vertices, existing + tuple(item for item in cuts if isinstance(item, PlanarCut))
        )
        vertices, _, volume = planar.convex_hull()
        if volume is None or volume <= 0:
            return None
        return ConvexHullRegion.fit(
            region.bounds,
            vertices,
            np.ones(vertices.shape[0], dtype=bool),
            sampling_box_slack=region.sampling_box_slack,
            normalize_variables=region.normalize_variables,
            normalize_growth_direction=region.normalize_growth_direction,
        )
    return None


def _append_cut(
    region: CandidateRegion,
    cut: PlanarCut | CornerCut,
    definition: RegionDefinition,
    *,
    prune_redundant: bool = True,
    detailed_redundancy: bool = True,
) -> CandidateRegion | None:
    """Append a type-compatible cut to a region, or return ``None``."""
    return _append_cuts(
        region,
        (cut,),
        definition,
        prune_redundant=prune_redundant,
        detailed_redundancy=detailed_redundancy,
    )


def _combined_sampling_box(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
) -> Box:
    """Assemble component sampling boxes into one full-design box."""
    lower = np.empty(layout.dimension, dtype=float)
    upper = np.empty(layout.dimension, dtype=float)
    for region, indices in zip(regions, layout.indices, strict=True):
        lower[indices] = region.sampling_box.lower
        upper[indices] = region.sampling_box.upper
    return Box(lower, upper)


def _numeric_region_measure(region: CandidateRegion) -> float:
    """Return a numeric optimization measure for generated or unconstrained regions."""

    measure = region.measure
    raw = np.asarray(region.sampling_box.measure if measure is None else measure)
    if raw.ndim != 0 or np.iscomplexobj(raw) or not np.isfinite(raw):
        raise ValueError("candidate-region measure must be a finite nonnegative real scalar")
    value = float(raw)
    if value < 0:
        raise ValueError("candidate-region measure must be a finite nonnegative real scalar")
    return value


def _component_measures(regions: Sequence[CandidateRegion]) -> FloatArray:
    """Return numeric component measures, using sampling-box measure when unavailable."""
    return np.asarray([_numeric_region_measure(region) for region in regions], dtype=float)


def _region_shape_points(region: CandidateRegion, sampling_box: Box) -> FloatArray:
    """Return boundary-definition points within the current component box.

    Parameters
    ----------
    region : CandidateRegion
        Component whose definition retains inside and excluded boundary evidence.
    sampling_box : Box
        Current component-coordinate limits for assembled shape samples.

    Returns
    -------
    FloatArray
        Unique eligible boundary rows; excluded evidence outside the box stays
        in the region definition without becoming a new shape sample.
    """
    definition = region.definition
    if definition is not None:
        eligible = sampling_box.classify(definition.samples)[0]
        shape = definition.samples[np.asarray(definition.is_shape, dtype=bool) & eligible]
        if shape.size:
            return np.unique(shape, axis=0)
    return np.empty((0, region.bounds.dimension), dtype=float)


def sample_component_shapes(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    sampling_box: Box,
    shape_type: ShapeType,
    rng: np.random.Generator,
    *,
    maximum_shape_samples: int | None = 100_000,
    candidate_sampler: ComponentSamplingStrategy | None = None,
) -> FloatArray:
    """Assemble full-design points from component boundary definitions.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    layout : ComponentLayout
        Zero-based mapping from component to full-design coordinates.
    sampling_box : Box
        Axis-aligned lower and upper limits in design-variable order. Boundary
        definition rows outside these limits are omitted from augmentation.
    shape_type : ShapeType
        Strategy identifier selecting the shape type behavior.
    rng : np.random.Generator
        Random generator whose state is advanced by stochastic operations.
    maximum_shape_samples : int | None, default=100000
        Preflight cap on the total eligible constructed rows; ``None`` removes
        the cap. The cap is checked before sampling complement coordinates.
    candidate_sampler : callable, optional
        Feasible full-design sampler used for advanced complement rows, with
        the same region/layout/count/generator inputs as component sampling.

    Returns
    -------
    FloatArray
        Full-design shape samples with shape ``(n_shape_samples, layout.dimension)``.
    """

    component_boxes = tuple(
        Box(sampling_box.lower[indices], sampling_box.upper[indices]) for indices in layout.indices
    )
    groups = tuple(
        tuple(
            np.unique(
                region.definition.samples[
                    np.asarray(region.definition.is_shape, dtype=bool)
                    & (region.definition.is_inside if inside else ~region.definition.is_inside)
                    & box.classify(region.definition.samples)[0]
                ],
                axis=0,
            )
            if region.definition is not None
            else np.empty((0, region.bounds.dimension))
            for region, box in zip(regions, component_boxes, strict=True)
        )
        for inside in (True, False)
    )
    definitions = tuple(
        _region_shape_points(region, box)
        for region, box in zip(regions, component_boxes, strict=True)
    )
    if not definitions or not any(points.shape[0] for points in definitions):
        return np.empty((0, layout.dimension), dtype=float)
    required = (
        sum(max(points.shape[0] for points in group) for group in groups)
        if shape_type is ShapeType.SIMPLE
        else sum(points.shape[0] for points in definitions)
    )
    if maximum_shape_samples is not None and required > maximum_shape_samples:
        raise ValueError("shape samples exceed maximum_shape_samples")
    if shape_type is ShapeType.SIMPLE:
        rows = []
        for group in groups:
            count = max(points.shape[0] for points in group)
            result = np.empty((count, layout.dimension), dtype=float)
            for points, indices in zip(group, layout.indices, strict=True):
                available = points.shape[0]
                result[:available, indices] = points
                if available < count:
                    result[available:, indices] = rng.uniform(
                        sampling_box.lower[indices],
                        sampling_box.upper[indices],
                        (count - available, indices.size),
                    )
            rows.append(result)
        return np.vstack(rows)
    advanced_rows: list[FloatArray] = []
    for points, indices in zip(definitions, layout.indices, strict=True):
        if points.shape[0] == 0:
            continue
        sampled = (
            sample_individual_feasible(regions, layout, points.shape[0], rng, maximum_padding=0)
            if candidate_sampler is None
            else candidate_sampler(regions, layout, points.shape[0], rng)
        )
        complements = _points(
            sampled.samples, layout.dimension, "candidate_sampler shape complements"
        ).copy()
        if complements.shape != (points.shape[0], layout.dimension) or np.any(
            ~np.isfinite(complements)
        ):
            raise ValueError("candidate_sampler returned invalid shape complements")
        if np.any(complements < sampling_box.lower) or np.any(complements > sampling_box.upper):
            raise ValueError("candidate_sampler shape complements must lie inside sampling_box")
        complements[:, indices] = points
        advanced_rows.append(complements)
    return (
        np.vstack(advanced_rows) if advanced_rows else np.empty((0, layout.dimension), dtype=float)
    )


def _initial_component_regions(
    initial_design: Box | object | Sequence[CandidateRegion],
    design_space: Box,
    layout: ComponentLayout,
    options: ComponentSsoOptions,
) -> tuple[tuple[CandidateRegion, ...], object]:
    """Validate initial component input and construct any missing regions."""

    if isinstance(initial_design, Sequence) and not isinstance(
        initial_design,
        (Box, np.ndarray, list),
    ):
        regions: tuple[CandidateRegion, ...] = tuple(initial_design)
        initial: object = regions
    elif (
        isinstance(initial_design, (tuple, list))
        and initial_design
        and hasattr(initial_design[0], "classify")
    ):
        regions = tuple(initial_design)
        initial = regions
    else:
        initial_box = coerce_box(initial_design)
        if initial_box.dimension != design_space.dimension:
            raise ValueError("initial design and design space dimensions differ")
        if np.any(initial_box.lower < design_space.lower) or np.any(
            initial_box.upper > design_space.upper
        ):
            raise ValueError("initial design must lie within the design space")
        regions_list: list[CandidateRegion] = []
        region: CandidateRegion
        for index in layout.indices:
            bounds = Box(design_space.lower[index], design_space.upper[index])
            initial_bounds = Box(initial_box.lower[index], initial_box.upper[index])
            if options.candidate_constructor is None:
                region = PlanarRegion(bounds, sampling_bounds=initial_bounds)
            elif options.candidate_constructor is BoundingBoxRegion:
                region = BoundingBoxRegion(bounds, initial_bounds)
            elif options.candidate_constructor is ConvexHullRegion:
                region = ConvexHullRegion(bounds, sampling_bounds=initial_bounds)
            else:
                factory = cast(CandidateRegionConstructor, options.candidate_constructor)
                region = factory(bounds, initial_bounds)
            regions_list.append(region)
        regions = tuple(regions_list)
        initial = initial_box
    if len(regions) != len(layout.indices):
        raise ValueError("initial regions and component count differ")
    for region, indices in zip(regions, layout.indices, strict=True):
        if not isinstance(
            region, (PlanarRegion, CornerRemovalRegion, BoundingBoxRegion, ConvexHullRegion)
        ):
            raise ValueError(
                "component trimming requires a supported bounded candidate region "
                "update capabilities"
            )
        if region.bounds.dimension != indices.size:
            raise ValueError("candidate-region and component dimensions differ")
        if np.any(region.bounds.lower < design_space.lower[indices]) or np.any(
            region.bounds.upper > design_space.upper[indices]
        ):
            raise ValueError("initial regions must lie within the design space")
    return regions, initial
