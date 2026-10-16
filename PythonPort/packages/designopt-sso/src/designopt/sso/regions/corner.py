"""Represent candidate regions by removing oriented corners from a design box.

Corner anchors and direction flags identify the open regions to exclude. Cut boundaries remain
included.
Membership combines these exclusions with design bounds and configured evidence bounds.
Bounded redundancy proofs retain all cuts when the configured proof limit is insufficient.
Trimming proposals construct candidate corner cuts and their removal masks from labeled samples.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import product

import numpy as np

from designopt.core import deficit_to_label_score
from designopt.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    as_float_array,
    as_vector,
)
from designopt.core.geometry import Box, grow_box

from .base import (
    MEASURE_ESTIMATION_SEED,
    MeasureEstimate,
    RegionClassification,
    RegionDefinition,
    TrimmingGeometryUnavailableError,
    _binary_labels,
    _definition_boxes,
    _estimate_measure,
    _extreme_evidence,
    _points,
    _positive_integer,
    _shape_definition,
    _strict_logical,
    _validate_design_bounds,
    _validate_initial_box,
)
from .trimming import CornerTrimmingOptions, _trimming_frame, _validate_candidate_budget


@dataclass(frozen=True, slots=True, eq=False)
class CornerCut(ImmutableArrayRecord):
    """Axis-aligned corner-removal anchor and orientation.

    Remove a point only when every directed coordinate inequality holds.
    True requires ``point[j] > anchor[j]``; false requires ``point[j] < anchor[j]``.
    Equality on any face remains retained. These strict inequalities define an
    open orthant, extending from the anchor in one direction on every axis.

    For anchor ``(2, 5)`` and direction ``(True, False)``, remove points with
    ``x > 2`` and ``y < 5``. Points with ``x == 2`` or ``y == 5`` remain retained.

    Attributes
    ----------
    anchor : FloatArray
        Removed-corner anchor with shape ``(dimension,)``.
    corner_direction : BoolArray
        Boolean per-axis mask: true removes above the anchor; false removes
        below it. All coordinate inequalities must hold for removal.
    """

    anchor: FloatArray
    corner_direction: BoolArray

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data."""
        anchor = as_vector(self.anchor, name="anchor")
        direction = np.asarray(self.corner_direction)
        if direction.dtype != np.bool_:
            raise TypeError("corner_direction must contain only Boolean values")
        if not anchor.size or direction.ndim != 1 or direction.shape != anchor.shape:
            raise ValueError("corner cut arrays must be equal one-dimensional vectors")
        object.__setattr__(self, "anchor", anchor)
        object.__setattr__(self, "corner_direction", direction)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def signed_anchor(self) -> FloatArray:
        """Return the threshold after orienting every corner toward positive infinity.

        Returns
        -------
        FloatArray
            Anchor coordinates multiplied by the cut direction signs.
        """

        return np.where(self.corner_direction, self.anchor, -self.anchor)


def prune_corner_cuts(
    cuts: Sequence[CornerCut],
    *,
    tolerance: float = 1e-10,
) -> tuple[CornerCut, ...]:
    """Remove duplicate or dominated corner orthants while preserving order.

    Parameters
    ----------
    cuts : Sequence[CornerCut]
        Selected corner cuts in input order.
    tolerance : float
        Retained nonnegative argument. Exact anchor dominance does not use a tolerance.

    Returns
    -------
    tuple[CornerCut, ...]
        Nonredundant corner cuts in stable input order.

    Notes
    -----
    Cuts with equal directions remove open orthants. A smaller signed anchor removes every point
    removed by a larger signed anchor. Keep only undominated anchors for each direction.
    """

    if tolerance < 0:
        raise ValueError("tolerance must be nonnegative")
    retained: list[CornerCut] = []
    for cut in cuts:
        matching = [
            index
            for index, other in enumerate(retained)
            if np.array_equal(cut.corner_direction, other.corner_direction)
        ]
        threshold = cut.signed_anchor
        dominated = any(np.all(retained[index].signed_anchor <= threshold) for index in matching)
        if dominated:
            continue
        retained = [
            other
            for index, other in enumerate(retained)
            if index not in matching or not np.all(threshold <= other.signed_anchor)
        ]
        retained.append(cut)
    return tuple(retained)


def _classify_corner_geometry(
    cuts: Sequence[CornerCut],
    bounds: Box,
    points: FloatArray,
) -> BoolArray:
    """Classify points against corner removals and design bounds.

    Parameters
    ----------
    cuts : sequence of CornerCut
        Open orthants to remove.
    bounds : Box
        Inclusive outer limits in the cut coordinate order.
    points : FloatArray
        Finite sample matrix with shape ``(n_samples, dimension)``.

    Returns
    -------
    BoolArray
        Aligned inside mask. A point is removed only when every directed difference is positive.

    Notes
    -----
    Strict inequalities leave cut boundaries inside. This helper ignores definition evidence
    so the redundancy proof examines the declared bounded geometry.
    """

    inside = bounds.classify(points)[0]
    for cut in cuts:
        directional = np.where(
            cut.corner_direction,
            points - cut.anchor,
            cut.anchor - points,
        )
        inside &= ~np.all(directional > 0, axis=1)
    return inside


def _detailed_corner_prune(
    cuts: Sequence[CornerCut],
    bounds: Box,
    evidence: FloatArray,
    *,
    use_only_anchors: bool,
    batch_size: int,
    maximum_cells: int = 100_000,
) -> tuple[CornerCut, ...]:
    """Delete cuts sequentially only after a bounded rectilinear proof.

    Anchors partition each coordinate into open cells and singleton faces.
    Membership is constant on every resulting product stratum. One midpoint
    or endpoint per stratum is therefore an exact certificate for these open
    orthant cuts, including lower-dimensional and empty retained geometry.
    If the explicit point-work cap is insufficient, every cut is retained.
    Finite evidence and projection choices do not establish redundancy.
    Rectilinear boundaries follow coordinate axes. A stratum is one cell interior, face, edge, or
    point.
    Membership stays constant within each such piece, so one representative suffices for that piece.

    Parameters
    ----------
    cuts : sequence of CornerCut
        Cuts considered for sequential removal.
    bounds : Box
        Domain in which redundancy must hold.
    evidence : FloatArray
        Retained inactive input. Finite sample agreement is not a geometric proof.
    use_only_anchors : bool
        Retained inactive selector. The proof always checks cells and boundary faces.
    batch_size : int
        Positive number of representatives classified per batch.
    maximum_cells : int
        Positive cap on the complete partition representative count.

    Returns
    -------
    tuple of CornerCut
        Cuts remaining after sequential proofs. Insufficient work returns every input cut.
    """
    del evidence, use_only_anchors
    maximum_cells = _positive_integer(maximum_cells, "maximum_cells")
    selected = list(cuts)
    axes = []
    for dimension in range(bounds.dimension):
        knots = np.unique(
            np.r_[
                bounds.lower[dimension],
                bounds.upper[dimension],
                [
                    cut.anchor[dimension]
                    for cut in selected
                    if bounds.lower[dimension] < cut.anchor[dimension] < bounds.upper[dimension]
                ],
            ]
        )
        axes.append(np.sort(np.r_[knots, knots[:-1] / 2.0 + knots[1:] / 2.0]))
    count = int(np.prod([axis.size for axis in axes], dtype=object))
    if count > maximum_cells:
        return tuple(selected)
    for cut in tuple(selected):
        others = [other for other in selected if other is not cut]
        redundant = True
        iterator = product(*axes)
        from itertools import islice

        while batch := list(islice(iterator, batch_size)):
            points = np.asarray(batch)
            without = _classify_corner_geometry(others, bounds, points)
            with_cut = _classify_corner_geometry((cut,), bounds, points)
            if np.any(without & ~with_cut):
                redundant = False
                break
        if redundant:
            selected.remove(cut)
    return tuple(selected)


def _detach_corner_cuts(
    cuts: Sequence[CornerCut],
    inside_samples: FloatArray,
    tolerance: float,
) -> tuple[CornerCut, ...]:
    """Align close, oppositely oriented anchor coordinates using inside spans.

    Parameters
    ----------
    cuts : sequence of CornerCut
        Cuts whose neighboring anchor coordinates may be aligned.
    inside_samples : FloatArray
        Inside evidence with one row per point and one column per coordinate.
    tolerance : float
        Nonnegative fraction of the inside span allowed for coordinate alignment.

    Returns
    -------
    tuple of CornerCut
        Replacement cuts. Zero tolerance or absent inside evidence leaves anchors unchanged.

    Notes
    -----
    Opposite orientation identifies candidate neighboring faces. Relative span allowances control
    which coordinates can collapse onto an earlier anchor. Positive tolerance can change geometry;
    this optional operation is separate from a redundancy proof.
    """

    if len(cuts) <= 1 or inside_samples.shape[0] == 0 or tolerance <= 0:
        return tuple(cuts)
    anchors = np.vstack([cut.anchor for cut in cuts]).copy()
    directions = np.vstack([cut.corner_direction for cut in cuts])
    allowed = tolerance * (np.max(inside_samples, axis=0) - np.min(inside_samples, axis=0))
    for index in range(len(cuts)):
        distance = anchors - anchors[index]
        distance[:, directions[index]] *= -1
        dimension = np.argmax(distance, axis=1)
        maximum = distance[np.arange(distance.shape[0]), dimension]
        should_collapse = np.abs(maximum) <= allowed[dimension]
        dimensions = (distance >= 0) & (distance <= allowed) & (directions != directions[index])
        for other in np.flatnonzero(should_collapse):
            anchors[other, dimensions[other]] = anchors[index, dimensions[other]]
    return tuple(
        CornerCut(anchor, direction) for anchor, direction in zip(anchors, directions, strict=True)
    )


@dataclass(frozen=True, slots=True, eq=False)
class CornerRemovalRegion(ImmutableArrayRecord):
    """Candidate region formed by removing oriented corner orthants.

    Each :class:`CornerCut` anchor and Boolean direction identifies one open corner to remove.
    This corner is an orthant: it extends from the anchor in one selected direction on every axis.
    The retained region also intersects the design bounds
    and, by default, the tight definition box.  ``measure`` is a repeatable
    Monte Carlo estimate.  ``definition=None`` denotes an uninitialized region.

    Attributes
    ----------
    bounds : Box
        Read-only outer design bounds.
    cuts : tuple[CornerCut, ...]
        Selected or accumulated corner cuts in component order.
    definition : RegionDefinition | None
        Retained region data. ``None`` means the region has not been generated.
    measure_samples : int | None
        Monte Carlo row count; ``None`` uses the configured factor times evidence rows.
    sampling_bounds : Box | None
        Axis-aligned lower and upper limits in design-variable order.
    detach_tolerance : float
        Inside-span fraction allowed for aligning close, oppositely oriented anchors.
        Positive values can change geometry; zero disables alignment.
    include_anchors_in_shape_definition : bool
        If true, mark evidence rows equal to corner-cut anchors as boundary
        shape rows in addition to coordinate extrema.
    normalize_growth_direction : bool
        If true, scale evidence displacements by design-domain widths for
        evidence growth and proportional/isotropic comparisons, default true.
        Widths no larger than machine epsilon use one. This flag does not
        change corner-direction or diagonal anchor weights.
    growth_direction_type : str
        ``proportional`` weights axes by limiting-face counts from inside evidence.
        ``isotropic`` selects axes with negative directed inside displacement.
        ``corner-direction`` uses physical distances to the removed corner's
        domain limits, independently of ``normalize_growth_direction``.
        ``diagonal`` uses equal weights, also independently of that flag.
        Every policy converts normalized signed weights to physical anchor
        movement by multiplying by the design-domain widths.
    check_redundant_trimming_growth : bool
        If true, prune dominated, duplicate, and optionally geometrically
        redundant corner cuts after moving their anchors during growth.
    check_redundant_trimming_update : bool
        If true, honor ``prune_redundant`` during :meth:`updated`; if false,
        append corner cuts without update-time redundancy pruning.
    check_duplicate_points_growth : bool
        If true, remove duplicate evidence rows after adding positively and
        negatively grown points and corner anchors.
    check_duplicate_points_update : bool
        If true, remove duplicate evidence rows after merging an update with
        prior samples and corner anchors.
    check_redundancy_cadence : int
        Number of update-time pruning events between detailed corner-cut
        checks; the counter resets after each detailed check.
    redundancy_maximum_cells : int
        Maximum rectilinear proof points; insufficient work retains every cut.
    redundancy_batch_size : int
        Positive number of exact partition points processed in each proof batch.
    perform_detailed_redundancy_check : bool
        If true, run geometric corner-cut redundancy pruning after the cheap
        checks when growth or cadence permits it.
    use_only_other_anchors_in_redundancy_check : bool
        Retained inactive control. Exact partition proof uses cells and faces,
        rather than selected sample or anchor evidence.
    measure_estimation_factor : int
        Multiplier used to derive the measure-estimation sample count.
    use_3d_operations : bool
        If true, use temporary arrays with axes (samples, cuts, coordinates).
        This supports any coordinate count, not only three-variable geometry.
        Temporary coordinate storage scales as samples times cuts times
        coordinates. False, the default, processes one cut at a time and limits
        that workspace to samples times coordinates. Both retain a sample-by-cut
        deficit matrix.
    compute_variant_score : bool
        If false, use the largest cut deficit, default false. If true, use
        negative geometric mean of inside margins or Euclidean norm of positive
        outside violations. Both preserve membership; :meth:`classify` combines
        the cut score with the selected box score.
    redundancy_check_count : int
        Number of completed growth or update checks since the detailed-check cadence restarted.
    trimming_options : CornerTrimmingOptions
        Read-only validated removal-proposal settings owned by this region.
        By default, proposals process one corner at a time to reduce coordinate workspace.
        Sample-by-corner distances and masks remain allocated. The direct
        :func:`corner_removal_candidates` helper
        separately defaults to vectorized coordinate operations.
    """

    bounds: Box
    cuts: tuple[CornerCut, ...] = ()
    definition: RegionDefinition | None = None
    measure_samples: int | None = None
    sampling_bounds: Box | None = None
    detach_tolerance: float = 0.0
    include_anchors_in_shape_definition: bool = True
    normalize_growth_direction: bool = True
    growth_direction_type: str = "proportional"
    check_redundant_trimming_growth: bool = False
    check_redundant_trimming_update: bool = True
    check_duplicate_points_growth: bool = False
    check_duplicate_points_update: bool = True
    check_redundancy_cadence: int = 10
    redundancy_batch_size: int = 64
    redundancy_maximum_cells: int = 100_000
    perform_detailed_redundancy_check: bool = True
    use_only_other_anchors_in_redundancy_check: bool = True
    measure_estimation_factor: int = 10
    use_3d_operations: bool = False
    compute_variant_score: bool = False
    redundancy_check_count: int = 0
    trimming_options: CornerTrimmingOptions = field(default_factory=CornerTrimmingOptions)

    _measure_cache: float | None = field(default=None, init=False, repr=False, compare=False)
    _estimate_cache: dict[tuple[int, int], MeasureEstimate] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
        metadata={"immutable": "opaque"},
    )

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data."""
        _validate_design_bounds(self.bounds)
        if not isinstance(self.trimming_options, CornerTrimmingOptions):
            raise TypeError("trimming_options must be CornerTrimmingOptions")
        if not np.isfinite(self.detach_tolerance) or self.detach_tolerance < 0:
            raise ValueError("detach_tolerance must be finite and nonnegative")
        if self.measure_samples is not None:
            object.__setattr__(
                self,
                "measure_samples",
                _positive_integer(self.measure_samples, "measure_samples"),
            )
        for name in (
            "check_redundancy_cadence",
            "redundancy_batch_size",
            "redundancy_maximum_cells",
            "measure_estimation_factor",
        ):
            object.__setattr__(self, name, _positive_integer(getattr(self, name), name))
        if self.redundancy_check_count < 0:
            raise ValueError("redundancy_check_count must be nonnegative")
        for name in (
            "include_anchors_in_shape_definition",
            "normalize_growth_direction",
            "check_redundant_trimming_growth",
            "check_redundant_trimming_update",
            "check_duplicate_points_growth",
            "check_duplicate_points_update",
            "perform_detailed_redundancy_check",
            "use_only_other_anchors_in_redundancy_check",
            "use_3d_operations",
            "compute_variant_score",
        ):
            object.__setattr__(self, name, _strict_logical(getattr(self, name), name))
        growth_type = self.growth_direction_type.casefold().replace("_", "-")
        if growth_type not in {"proportional", "isotropic", "corner-direction", "diagonal"}:
            raise ValueError(
                "growth_direction_type must be proportional, isotropic, "
                "corner-direction, or diagonal"
            )
        object.__setattr__(self, "growth_direction_type", growth_type)
        if self.sampling_bounds is not None:
            if self.sampling_bounds.dimension != self.bounds.dimension:
                raise ValueError("sampling bounds and design bounds dimensions differ")
            if np.any(self.sampling_bounds.lower < self.bounds.lower) or np.any(
                self.sampling_bounds.upper > self.bounds.upper
            ):
                raise ValueError("sampling bounds must lie inside design bounds")
        if any(not isinstance(cut, CornerCut) for cut in self.cuts):
            raise TypeError("cuts must contain CornerCut records")
        if any(cut.anchor.size != self.bounds.dimension for cut in self.cuts):
            raise ValueError("corner cut dimensions differ from the region")
        if (
            self.definition is not None
            and self.definition.samples.shape[1] != self.bounds.dimension
        ):
            raise ValueError("definition and bounds dimensions differ")

        object.__setattr__(self, "cuts", tuple(self.cuts))
        ImmutableArrayRecord.__post_init__(self)

    @property
    def sampling_box(self) -> Box:
        """Return explicit sampling bounds or the tight definition box.

        Returns
        -------
        Box
            Explicit proposal limits, or bounds inferred from retained evidence.
        """
        if self.sampling_bounds is not None:
            return self.sampling_bounds
        if self.definition is None:
            return self.bounds
        return _definition_boxes(self.definition, self.bounds)[0]

    @property
    def active_design(self) -> FloatArray:
        """Return retained definition points currently classified inside.

        Returns
        -------
        FloatArray
            Retained inside evidence with shape ``(n_active, dimension)``.
        """
        active = (
            np.empty((0, self.bounds.dimension), dtype=float)
            if self.definition is None
            else self.definition.samples[self.definition.is_inside]
        )
        return active

    @property
    def measure(self) -> float | None:
        """Estimate region volume, or return ``None`` before generation.

        Returns
        -------
        float | None
            Geometric measure. If unavailable, return ``None``.

        The Monte Carlo estimate uses a local generator seeded with
        :data:`MEASURE_ESTIMATION_SEED` rather than a caller-supplied one, so
        querying the property is repeatable and free of side effects on any
        caller-supplied generator.
        """
        if self._measure_cache is not None:
            return self._measure_cache
        if self.definition is None:
            return None
        result = self.estimate_measure()
        object.__setattr__(self, "_measure_cache", result.value)
        return result.value

    def estimate_measure(
        self,
        number_samples: int | None = None,
        *,
        seed: int = MEASURE_ESTIMATION_SEED,
        maximum_evaluations: int | None = 100_000,
        refresh: bool = False,
    ) -> MeasureEstimate:
        """Return a bounded estimate with count, cache and sampling uncertainty.

        Each read-only geometry owns its cache. Changing the requested sample
        count or seed refines independently without changing the scalar
        ``measure`` property's configured estimate. No caller random number generator (RNG) is
        consumed.

        Uniformly sample the proposal box and scale its volume by the fraction inside the region.
        This is Monte Carlo estimation.
        Reusing an estimate for the same count and seed is memoization.

        Parameters
        ----------
        number_samples : int or None
            Positive count. ``None`` uses ``measure_samples`` or the configured evidence-row factor.
        seed : int
            Seed of the local random number generator.
        maximum_evaluations : int or None
            Nonnegative cap on newly classified rows. ``None`` removes this cap.
        refresh : bool
            Recompute an existing count-and-seed estimate.

        Returns
        -------
        MeasureEstimate
            Measure, row counts, cache flag, seed, and estimated sampling error.
            Undefined geometry returns ``None`` value and zero work.

        Raises
        ------
        ValueError
            Inputs are invalid.
        GeometryUnavailableError
            An uncached estimate exceeds ``maximum_evaluations``. Its status is ``work-limit``.
        """
        return _estimate_measure(self, number_samples, seed, maximum_evaluations, refresh)

    def classify(
        self,
        samples: object,
        include_bounding_box: bool = True,
    ) -> RegionClassification:
        """Classify points against removed corners and optional tight bounds.

        Parameters
        ----------
        samples : object
            Values with samples on the first axis.
        include_bounding_box : bool
            If true, also restrict membership to the tight box around retained
            definition evidence; if false, apply only outer bounds and cuts.

        Returns
        -------
        RegionClassification
            Membership mask and one ranking score per row. Nonpositive scores
            identify accepted rows. The configured cut score is combined with
            the selected box score through a maximum.

        Notes
        -----
        A cut's deficit is the smallest directed coordinate difference from its
        anchor. Positive means every strict inequality holds and removes the row.
        With ``compute_variant_score=False``, use the largest cut deficit.
        With true, inside rows use the negative geometric mean of deficit
        margins. Outside rows use the Euclidean norm of positive deficits.
        See :func:`designopt.core.evaluation.deficit_to_label_score`.
        Both modes preserve the corner membership rule. The selected box also
        constrains membership and the final score. These aggregate scores need
        not be distances to the retained region, especially with unequal units.
        """
        points = _points(samples, self.bounds.dimension)
        include_bounding_box = _strict_logical(include_bounding_box, "include_bounding_box")
        if self.definition is None and not self.cuts:
            return RegionClassification(*self.sampling_box.classify(points))
        definition_box = self.sampling_box
        if not self.cuts:
            inside, score = (definition_box if include_bounding_box else self.bounds).classify(
                points
            )
            return RegionClassification(inside, score)
        if self.use_3d_operations:
            anchors = np.stack([cut.anchor for cut in self.cuts])
            directions = np.stack([cut.corner_direction for cut in self.cuts])
            directional = np.where(
                directions[None, :, :],
                points[:, None, :] - anchors[None, :, :],
                anchors[None, :, :] - points[:, None, :],
            )
            deficits = np.min(directional, axis=2)
            removed = np.any(np.all(directional > 0, axis=2), axis=1)
        else:
            removed_scores: list[FloatArray] = []
            removed = np.zeros(points.shape[0], dtype=bool)
            for cut in self.cuts:
                directional_cut = np.where(
                    cut.corner_direction,
                    points - cut.anchor,
                    cut.anchor - points,
                )
                removed |= np.all(directional_cut > 0, axis=1)
                removed_scores.append(np.min(directional_cut, axis=1))
            deficits = np.column_stack(removed_scores)
        if self.compute_variant_score:
            inside, score = deficit_to_label_score(deficits)
        else:
            score = np.max(deficits, axis=1)
            inside = ~removed
        bounding_box = definition_box if include_bounding_box else self.bounds
        bounds_inside, bounds_score = bounding_box.classify(points)
        inside &= bounds_inside
        score = np.maximum(score, bounds_score)
        return RegionClassification(inside, score)

    def generated(
        self,
        samples: object,
        trimming_information: Sequence[CornerCut] | None = None,
    ) -> CornerRemovalRegion:
        """Replace corner cuts and definition evidence in a new read-only region.

        Parameters
        ----------
        samples : object
            Values with samples on the first axis.
        trimming_information : Sequence[CornerCut] | None
            Corner cuts for the new region. ``None`` applies no cuts.

        Returns
        -------
        CornerRemovalRegion
            New region generated from the supplied samples and trimming cuts.
        """
        points = _points(samples, self.bounds.dimension)
        cuts = () if trimming_information is None else tuple(trimming_information)
        provisional = replace(
            self,
            cuts=cuts,
            definition=RegionDefinition(points, np.ones(points.shape[0], dtype=bool)),
            sampling_bounds=None,
            redundancy_check_count=0,
        )
        labels = provisional.classify(points, include_bounding_box=False).is_inside
        shape = _shape_definition(
            points,
            labels,
            [cut.anchor for cut in cuts],
            include_anchors=self.include_anchors_in_shape_definition,
        )
        return replace(provisional, definition=RegionDefinition(points, labels, shape))

    def generate_candidate_space(
        self,
        samples: object,
        trimming_information: Sequence[CornerCut] | None = None,
    ) -> CornerRemovalRegion:
        """Compatibility spelling for :meth:`generated`.

        Parameters
        ----------
        samples : object
            Values with samples on the first axis.
        trimming_information : Sequence[CornerCut] | None
            Corner cuts for the new region. ``None`` applies no cuts.

        Returns
        -------
        CornerRemovalRegion
            New corner region with retained samples and geometric labels in its definition.
        """

        return self.generated(samples, trimming_information)

    def update_candidate_space(
        self,
        samples: object,
        is_inside: object | None = None,
        trimming_information: Sequence[CornerCut] | None = None,
    ) -> CornerRemovalRegion:
        """Return a new read-only region with updated samples and cuts.

        Parameters
        ----------
        samples : object
            Values with samples on the first axis.
        is_inside : object | None
            Corner geometry determines labels from cuts; supplied labels do
            not replace geometric membership.
        trimming_information : Sequence[CornerCut] | None
            Additional corner cuts. ``None`` adds no cuts.

        Returns
        -------
        CornerRemovalRegion
            New read-only region containing the supplied corner cuts and evidence.
        """

        points = _points(samples, self.bounds.dimension)
        if is_inside is not None:
            _binary_labels(is_inside, points.shape[0])
        supplied = () if trimming_information is None else tuple(trimming_information)
        return self.updated(
            supplied,
            RegionDefinition(points, np.ones(points.shape[0], dtype=bool)),
        )

    def updated(
        self,
        cuts: Sequence[CornerCut],
        definition: RegionDefinition | None = None,
        *,
        prune_redundant: bool = True,
        redundancy_tolerance: float = 1e-10,
    ) -> CornerRemovalRegion:
        """Return a corner-removal region with new cuts and evidence.

        Parameters
        ----------
        cuts : Sequence[CornerCut]
            Additional corner cuts in input order.
        definition : RegionDefinition | None
            Evidence associated with the new cuts; ``None`` supplies no new points.
        prune_redundant : bool
            Whether to discard dominated or duplicate corner cuts.
        redundancy_tolerance : float
            Retained nonnegative argument passed to exact anchor-dominance pruning.

        Returns
        -------
        CornerRemovalRegion
            Read-only region containing the retained cuts and merged evidence.

        Notes
        -----
        The merged evidence keeps only the coordinate extrema of the earlier evidence (see
        :func:`_extreme_evidence`), then adds the new samples and all cut anchors.
        """
        combined = self.cuts + tuple(cuts)
        new_points = (
            np.empty((0, self.bounds.dimension), dtype=float)
            if definition is None
            else definition.samples
        )
        if self.definition is None:
            return replace(self.generated(new_points, combined), sampling_bounds=self.sampling_box)
        evidence = np.vstack(
            (
                _extreme_evidence(self.definition),
                new_points,
                *(cut.anchor[None, :] for cut in combined),
            )
        )
        if self.check_duplicate_points_update:
            evidence = np.unique(evidence, axis=0)
        check_count = self.redundancy_check_count
        should_prune = prune_redundant and self.check_redundant_trimming_update
        if should_prune:
            combined = prune_corner_cuts(combined, tolerance=redundancy_tolerance)
            check_count += 1
            if check_count >= self.check_redundancy_cadence:
                check_count = 0
                if self.perform_detailed_redundancy_check:
                    combined = _detailed_corner_prune(
                        combined,
                        self.bounds,
                        evidence,
                        use_only_anchors=self.use_only_other_anchors_in_redundancy_check,
                        batch_size=self.redundancy_batch_size,
                        maximum_cells=self.redundancy_maximum_cells,
                    )
        provisional = replace(
            self,
            cuts=combined,
            definition=RegionDefinition(evidence, np.ones(evidence.shape[0], dtype=bool)),
            sampling_bounds=self.sampling_box,
            redundancy_check_count=check_count,
        )
        labels = provisional.classify(evidence, include_bounding_box=False).is_inside
        if self.detach_tolerance > 0 and combined:
            combined = _detach_corner_cuts(
                combined,
                evidence[labels],
                self.detach_tolerance,
            )
            provisional = replace(provisional, cuts=combined)
            labels = provisional.classify(evidence, include_bounding_box=False).is_inside
        shape = _shape_definition(
            evidence,
            labels,
            [cut.anchor for cut in combined],
            include_anchors=self.include_anchors_in_shape_definition,
        )
        return replace(provisional, definition=RegionDefinition(evidence, labels, shape))

    def initialize_from_box(self, initial_box: Box) -> CornerRemovalRegion:
        """Initialize a separate region from a bounded local proposal box.

        Parameters
        ----------
        initial_box : Box
            Initial local envelope contained within the outer design domain.

        Returns
        -------
        CornerRemovalRegion
            Region initialized from the envelope, retaining all object options.
        """
        _validate_initial_box(self.bounds, initial_box)
        return replace(
            self, cuts=(), definition=None, sampling_bounds=initial_box, redundancy_check_count=0
        )

    def propose_trimming(
        self, samples: object, remove_index: int, is_keep: object
    ) -> tuple[BoolArray, tuple[object, ...]]:
        """Propose removals using this region's validated trimming options.

        By default, process one corner at a time to reduce coordinate workspace.
        Sample-by-corner distances and masks remain allocated. The direct
        :func:`corner_removal_candidates` helper
        separately defaults to vectorized coordinate operations.

        Parameters
        ----------
        samples : object
            All sample rows currently inside this component, in local coordinates.
        remove_index : int
            Zero-based rejected-row index within samples.
        is_keep : object
            Binary mask selecting retained data from the supplied rows.

        Returns
        -------
        tuple of numpy.ndarray and tuple
            Removal-mask columns and corresponding geometry description.
        """
        return corner_removal_candidates(
            samples,
            remove_index,
            is_keep,
            corners_to_test=self.trimming_options.corners_to_test,
            trimming_slack=self.trimming_options.trimming_slack,
            consider_only_keep_in_slack=self.trimming_options.consider_only_keep_in_slack,
            normalize_variables=self.trimming_options.normalize_variables,
            use_vectorized_operations=self.trimming_options.use_vectorized_operations,
            maximum_candidates=self.trimming_options.maximum_candidates,
        )

    def apply_trimming(
        self, samples: object, is_inside: object, information: Sequence[object]
    ) -> CornerRemovalRegion:
        """Apply selected object-owned proposals to a separate region.

        Parameters
        ----------
        samples : object
            Local component rows used to refresh definition evidence.
        is_inside : object
            Binary labels after selected removals. They are validated; combined cuts determine
            the returned geometric labels.
        information : sequence of object
            Geometry data returned by this region's previous proposal operation.

        Returns
        -------
        CornerRemovalRegion
            Updated region with the same validated configuration.

        Notes
        -----
        Each selected open orthant is added to the existing cuts. Membership is recomputed from
        geometry, because finite row labels cannot define membership between samples.
        """
        if not all(isinstance(item, CornerCut) for item in information):
            raise TypeError("information must contain CornerCut payloads")
        cuts = tuple(item for item in information if isinstance(item, CornerCut))
        return self.update_candidate_space(samples, is_inside, cuts)

    def expanded(self, growth_rate: float) -> CornerRemovalRegion:
        """Move corner anchors and definition evidence outward within bounds.

        Parameters
        ----------
        growth_rate : float
            Nonnegative step multiplied by outer-domain widths after direction normalization.

        Returns
        -------
        CornerRemovalRegion
            New read-only region expanded within its design bounds.

        Notes
        -----
        Moving an anchor toward its removed corner enlarges the retained region.
        The selected policy sets axis weights; corner signs orient movement.
        Proportional and isotropic policies compare inside evidence with each
        anchor. ``normalize_growth_direction`` scales those comparisons and
        evidence-to-centroid directions. Proportional weights count limiting
        faces; isotropic weights use signs of directed evidence displacements.
        Corner-direction instead uses physical distances to domain faces.
        Diagonal uses equal weights. Neither anchor policy uses that flag.
        Every anchor step normalizes its weight vector, then multiplies each
        coordinate by the domain width and ``growth_rate``. Evidence steps also
        use domain widths after direction normalization. This expresses step
        size as a fraction of the corresponding variable's range.
        Definition evidence moves away from and toward its inside centroid.
        All moved coordinates are clipped to the outer domain before membership is recomputed.
        The grown evidence keeps the coordinate extrema of the earlier evidence (see
        :func:`_extreme_evidence`), both moved copies of every earlier row, and the anchors.
        """
        if not np.isfinite(growth_rate) or growth_rate < 0:
            raise ValueError("growth_rate must be nonnegative and finite")
        if growth_rate == 0:
            return self
        grown_envelope = grow_box(self.sampling_box, self.bounds, growth_rate)
        if self.definition is None:
            # Numeric box and point seeds have a real, expandable envelope.
            return replace(self, sampling_bounds=grown_envelope)
        scale = (
            np.where(self.bounds.lengths > np.finfo(float).eps, self.bounds.lengths, 1.0)
            if self.normalize_growth_direction
            else np.ones(self.bounds.dimension)
        )
        inside = self.active_design / scale
        grown: list[CornerCut] = []
        for cut in self.cuts:
            if self.growth_direction_type == "diagonal":
                direction = np.ones(self.bounds.dimension)
            elif self.growth_direction_type == "corner-direction":
                direction = np.where(
                    cut.corner_direction,
                    self.bounds.upper - cut.anchor,
                    cut.anchor - self.bounds.lower,
                )
            elif inside.shape[0] == 0:
                direction = np.ones(self.bounds.dimension)
            else:
                distance = inside - cut.anchor / scale
                distance[:, cut.corner_direction] *= -1
                if self.growth_direction_type == "proportional":
                    direction = np.bincount(
                        np.argmax(distance, axis=1),
                        minlength=self.bounds.dimension,
                    ).astype(float)
                else:
                    direction = np.any(distance < 0, axis=0).astype(float)
            direction = np.where(cut.corner_direction, direction, -direction)
            norm = max(float(np.linalg.norm(direction)), np.finfo(float).eps)
            anchor = np.clip(
                cut.anchor + growth_rate * self.bounds.lengths * direction / norm,
                self.bounds.lower,
                self.bounds.upper,
            )
            removes_interior = np.all(
                np.where(
                    cut.corner_direction,
                    anchor < self.bounds.upper,
                    anchor > self.bounds.lower,
                )
            )
            if removes_interior:
                grown.append(CornerCut(anchor, cut.corner_direction))
        anchors = tuple(grown)
        if self.check_redundant_trimming_growth:
            anchors = prune_corner_cuts(anchors)
            if self.perform_detailed_redundancy_check:
                anchors = _detailed_corner_prune(
                    anchors,
                    self.bounds,
                    self.definition.samples,
                    use_only_anchors=self.use_only_other_anchors_in_redundancy_check,
                    batch_size=self.redundancy_batch_size,
                    maximum_cells=self.redundancy_maximum_cells,
                )
        if self.detach_tolerance > 0 and anchors:
            anchors = _detach_corner_cuts(
                anchors,
                self.active_design,
                self.detach_tolerance,
            )
        active = self.active_design
        center = (
            np.mean(active, axis=0)
            if active.shape[0]
            else (self.bounds.lower + self.bounds.upper) / 2
        )
        sample_direction = (self.definition.samples - center) / scale
        sample_norms = np.linalg.norm(sample_direction, axis=1)
        sample_unit = np.divide(
            sample_direction,
            sample_norms[:, None],
            out=np.zeros_like(sample_direction),
            where=sample_norms[:, None] > np.finfo(float).eps,
        )
        movement = growth_rate * self.bounds.lengths * sample_unit
        positive = np.clip(
            self.definition.samples + movement,
            self.bounds.lower,
            self.bounds.upper,
        )
        negative = np.clip(
            self.definition.samples - movement,
            self.bounds.lower,
            self.bounds.upper,
        )
        evidence = np.vstack(
            (
                _extreme_evidence(self.definition),
                positive,
                negative,
                *(cut.anchor[None, :] for cut in anchors),
            )
        )
        if self.check_duplicate_points_growth:
            evidence = np.unique(evidence, axis=0)
        provisional = replace(
            self,
            cuts=anchors,
            definition=RegionDefinition(evidence, np.ones(evidence.shape[0], dtype=bool)),
            sampling_bounds=grown_envelope,
        )
        labels = provisional.classify(evidence, include_bounding_box=False).is_inside
        shape = _shape_definition(
            evidence,
            labels,
            [cut.anchor for cut in anchors],
            include_anchors=self.include_anchors_in_shape_definition,
        )
        return replace(provisional, definition=RegionDefinition(evidence, labels, shape))


def all_corner_directions(dimension: int) -> tuple[BoolArray, ...]:
    """Return all Boolean corner orientations for a nonnegative dimension.

    Parameters
    ----------
    dimension : int
        Number of design coordinates. Each direction has one Boolean entry per coordinate.

    Returns
    -------
    tuple[BoolArray, ...]
        ``2**dimension`` Boolean vectors, each with shape ``(dimension,)``.
        Under :class:`CornerCut`, true removes strictly above its anchor and
        false removes strictly below it. Removal requires every coordinate
        inequality; equality remains retained.

    Notes
    -----
    Each coordinate has two possible orientations. Their Cartesian product
    therefore contains ``2**dimension`` open orthants.
    """

    return tuple(
        np.asarray(values, dtype=bool) for values in product((False, True), repeat=dimension)
    )


def corner_cut_candidates(
    remove: object,
    keep: object,
    *,
    away_only: bool = True,
    slack: float = 0.5,
) -> tuple[CornerCut, ...]:
    """Construct open corner cuts anchored between the rejected point and kept centroid.

    An orthant extends from its anchor in one selected direction on every coordinate axis.

    Parameters
    ----------
    remove : object
        One finite rejected vector with shape ``(dimension,)``.
    keep : object
        Finite retained reference matrix with shape ``(n_keep, dimension)``.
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

    Raises
    ------
    TrimmingGeometryUnavailableError
        A common coordinate scale cannot preserve nonzero finite input values.

    Notes
    -----
    Wide coordinates use a common power-of-two scale before the centroid and
    anchor interpolation. The resulting physical anchor keeps the same slack.
    Direction flags select the removed open orthant. Its boundary remains included.
    """

    rejected = as_float_array(remove, name="remove")
    retained = as_float_array(keep, name="keep")
    if rejected.ndim != 1 or retained.ndim != 2 or retained.shape[1] != rejected.size:
        raise ValueError("remove/keep dimensions differ")
    if retained.shape[0] == 0:
        return ()
    frame, coordinate_exponent = _trimming_frame(np.vstack((rejected[None, :], retained)))
    rejected, retained = frame[0], frame[1:]
    center = np.mean(retained, axis=0)
    anchor = np.ldexp(rejected * slack + center * (1 - slack), coordinate_exponent)
    directions: tuple[BoolArray, ...] = (
        (rejected >= center,) if away_only else all_corner_directions(rejected.size)
    )
    return tuple(CornerCut(anchor, direction) for direction in directions)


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
    maximum_candidates: int | None = None,
) -> tuple[BoolArray, tuple[CornerCut, ...]]:
    """Construct corner-removal masks and cuts from labeled samples.

    An orthant extends from its anchor in one selected direction on every coordinate axis.
    Vectorized operations calculate many candidate distances together as arrays.

    Parameters
    ----------
    samples : object
        Values with samples on the first axis.
    remove_index : int
        Zero-based index of the target row proposed for removal. Removal is
        not guaranteed; inspect its entries in the returned mask.
    is_keep : object
        One Boolean entry per sample. True identifies preferred keep evidence,
        not a guarantee of survival under every proposed cut.
    corners_to_test : str
        ``all`` tests ``2**dimension`` orientations, the default. ``away`` tests
        one orientation away from the kept centroid, the coordinate-wise mean.
        See the table below for the search and work tradeoff.
    trimming_slack : float
        Fraction in [0, 1], default 0.5. Zero uses the full allowed displacement
        on each limiting face, capped by sample bounds; 0.5 uses half. One
        leaves the anchor at the target. This is not centroid interpolation.
    consider_only_keep_in_slack : bool
        If true, only preferred keep rows limit corner displacement, default
        true. Otherwise every row outside the open corner may limit it. The
        target itself can then block displacement on a face and remain retained.
    normalize_variables : bool
        If true, divide corner distances by each variable's full sample span
        when determining limiting dimensions and slack, default true. Equal
        fractions of nonzero ranges receive equal weight. This can change
        limiting faces and retained geometry. A zero span uses working scale one.
    use_vectorized_operations : bool, default=True
        If True, use arrays with axes (samples, corners, coordinates). Coordinate workspace
        grows as their product. If False, process one corner at a time.
        Both retain sample-by-corner distances and masks. This direct helper defaults
        to True; :class:`CornerTrimmingOptions` and corner regions default to False.
    maximum_candidates : int | None
        Optional orthant enumeration cap; None permits any candidate count.

    Returns
    -------
    tuple[BoolArray, tuple[CornerCut, ...]]
        Removal matrix with shape ``(n_samples, n_cuts)`` and aligned corner cuts.
        True marks a removed sample. Inspect target removal and preferred-row
        loss for each column; neither outcome is guaranteed by the input labels.

    Raises
    ------
    TrimmingGeometryUnavailableError
        Finite arithmetic cannot preserve proposal coordinates or anchors.
    ValueError
        Samples or settings are invalid, or the orthant count exceeds ``maximum_candidates``.

    Notes
    -----
    A common binary scale prevents overflow before calculating distances and
    slack. It preserves the selected corner search and normalization policy.
    Unavailable arithmetic cannot mean an ordinary proposal that removes no rows.
    Each sample's largest signed coordinate distance identifies its limiting
    face. For each axis, choose the nearest allowed evidence on that limiting
    face, capped by the corresponding full-sample bound. Move the anchor by
    that displacement times ``1 - trimming_slack``. Thus zero uses the full
    allowance and 0.5 uses half; neither means centroid interpolation.
    Slack one leaves the target at the anchor. Strict corner inequalities retain
    that target and every boundary face. Other allowed evidence can also prevent
    target removal. Preferred keep labels guide placement without certifying
    that every preferred row survives.

    ======= ================================== =====================
    Mode    Orientations                       Candidate count
    ======= ================================== =====================
    all     Every Boolean direction            2**dimension
    away    One direction away from centroid   1
    ======= ================================== =====================

    All exhausts orientations for this anchor construction, not every possible
    corner placement. Its count grows exponentially with dimension. Away saves
    distance work and memory but can miss an orientation with a better retained
    region or less preferred-row loss. The candidate budget applies before enumeration.
    """

    points = as_float_array(samples, name="samples", ndim=2)
    keep = _binary_labels(is_keep, points.shape[0], "is_keep")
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

    _validate_candidate_budget(maximum_candidates)
    mode = corners_to_test.casefold().replace("_", "-")
    if mode not in {"all", "away"}:
        raise ValueError("corners_to_test must be all or away")
    candidate_count = 2 ** points.shape[1] if mode == "all" else 1
    if maximum_candidates is not None and candidate_count > maximum_candidates:
        raise ValueError("trimming proposals exceed maximum_candidates")
    points, coordinate_exponent = _trimming_frame(points)
    remove = points[remove_index]
    if mode == "all":
        directions = np.asarray(all_corner_directions(points.shape[1]), dtype=bool)
    else:
        directions = (remove >= np.mean(points[keep], axis=0))[None, :]
    sign = np.where(directions, -1.0, 1.0)
    lower = np.min(points, axis=0)
    upper = np.max(points, axis=0)
    scale = upper - lower if normalize_variables else np.ones(points.shape[1])
    scale = np.where(scale != 0, scale, 1.0)
    anchors = np.broadcast_to(remove, directions.shape).copy()

    def distances(current_anchors: FloatArray) -> tuple[FloatArray, np.ndarray]:
        """Return cut distances and their limiting dimensions.

        Parameters
        ----------
        current_anchors : FloatArray
            Corner anchor coordinates with one anchor per row.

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
    with np.errstate(over="ignore", under="ignore"):
        anchors = np.ldexp(anchors, coordinate_exponent)
    if np.any(~np.isfinite(anchors)):
        raise TrimmingGeometryUnavailableError("corner trimming arithmetic is unavailable")
    cuts = tuple(
        CornerCut(anchor, direction) for anchor, direction in zip(anchors, directions, strict=True)
    )
    return np.asarray(maximum_distance < 0, dtype=bool), cuts
