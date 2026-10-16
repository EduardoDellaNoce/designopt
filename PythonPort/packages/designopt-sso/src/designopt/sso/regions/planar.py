"""Represent candidate regions with a design box and planar cuts.

Membership requires each point to satisfy every retained half-space and the applicable bounds.
Cut normals define the retained side of each plane. Growth moves the boundaries within the outer
design domain.
Redundancy checks remove cuts only under the configured proof procedure.
Trimming proposals construct candidate planes and their removal masks from labeled samples.
Planar, bounding-box, and convex-hull regions use these proposals.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import comb

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError

from designopt.core import deficit_to_label_score
from designopt.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_vector,
)
from designopt.core.geometry import Box, grow_box

from .._geometry_policy import GeometryUnavailableError
from ._planar_geometry import (
    _weighted_terms,
    cut_restricts_box,
    displacement_directions,
    normalized_halfspaces,
    planar_deficits,
    unit_directions,
)
from .base import (
    MEASURE_ESTIMATION_SEED,
    MeasureEstimate,
    RegionClassification,
    RegionDefinition,
    TrimmingGeometryUnavailableError,
    _binary_labels,
    _binary_logical,
    _definition_boxes,
    _estimate_measure,
    _extreme_evidence,
    _integer,
    _points,
    _positive_integer,
    _shape_definition,
    _strict_logical,
    _validate_design_bounds,
    _validate_initial_box,
)
from .trimming import PlanarTrimmingOptions, _trimming_frame


@dataclass(frozen=True, slots=True, eq=False)
class PlanarHullEvidence(ImmutableArrayRecord):
    """Store reconstructed geometry or an explicit reason it is unavailable.

    Attributes
    ----------
    vertices, simplices : numpy.ndarray | None
        Free-coordinate vertices and facet indices. ``None`` means unavailable.
        Empty arrays describe a completed reconstruction of an empty region.
    measure : float | None
        Measure in the returned free-coordinate space, or ``None`` when
        unavailable. A nonempty lower-dimensional slice has zero measure.
        A feasible fully fixed point has measure one by the zero-dimensional
        convention; an infeasible point has zero.
    complete : bool
        Whether reconstruction completed within the work and arithmetic limits.
    status : str
        ``complete``, ``undefined``, ``work-limit``, or ``arithmetic-unavailable``.
    """

    vertices: FloatArray | None
    simplices: IntArray | None
    measure: float | None
    complete: bool
    status: str


@dataclass(frozen=True, slots=True, eq=False)
class PlanarCut(ImmutableArrayRecord):
    """One normalized inward-facing half-space cut.

    A point is inside when ``point @ direction >= threshold``, where
    ``direction = inward_normal / normalization``.  All vectors have shape
    ``(dimension,)``; zero normalization entries are replaced by one. Ratios
    outside floating-point range use a positive rescaling of the same direction.
    A half-space includes a plane and all points on one side. Its normal is perpendicular to that
    plane.

    Attributes
    ----------
    anchor : FloatArray
        Point on the cutting plane with shape ``(dimension,)``.
    inward_normal : FloatArray
        Finite, nonzero numerator of the scaled cut direction. Signed
        normalization can reverse individual components of this vector.
    normalization : FloatArray
        Finite per-dimension scale factors used when evaluating signed distances.
        Negative entries are accepted. Zero entries use the value one.
    """

    anchor: FloatArray
    inward_normal: FloatArray
    normalization: FloatArray

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data."""
        anchor = as_vector(self.anchor, name="anchor")
        normal = as_vector(self.inward_normal, name="inward_normal")
        normalization = as_vector(self.normalization, name="normalization")
        if not anchor.size or normal.shape != anchor.shape or normalization.shape != anchor.shape:
            raise ValueError("planar cut arrays must be equal one-dimensional vectors")
        if not np.any(normal != 0.0):
            raise ValueError("inward_normal must be nonzero")
        safe = np.where(normalization != 0, normalization, 1.0)
        object.__setattr__(self, "anchor", anchor)
        object.__setattr__(self, "inward_normal", normal)
        object.__setattr__(self, "normalization", safe)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def direction(self) -> FloatArray:
        """Return the scaled inward direction used by the half-space test.

        Returns
        -------
        FloatArray
            Scaled cut direction pointing toward the retained half-space. If the
            direct ratio is unrepresentable, an equivalent unit direction is used.
        """

        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            direction = self.inward_normal / self.normalization
        if np.all(np.isfinite(direction)) and np.any(direction != 0):
            return direction
        return _unit_cut_direction(self)

    @property
    def threshold(self) -> float:
        """Return the threshold in ``point @ direction >= threshold`` form.

        Returns
        -------
        float
            Signed threshold used by the planar-cut half-space test.
        """

        return float(self.anchor @ self.direction)


def _unit_cut_direction(cut: PlanarCut) -> FloatArray:
    """Normalize a nonzero cut direction without multiplying extreme scales.

    Parameters
    ----------
    cut : PlanarCut
        Valid finite nonzero normal and finite nonzero normalization entries.

    Returns
    -------
    FloatArray
        Unit direction for the same retained half-space. Logarithmic ratios
        avoid overflow and complete underflow before unit normalization.
    """
    nonzero = cut.inward_normal != 0
    magnitude = np.log(np.abs(cut.inward_normal[nonzero])) - np.log(
        np.abs(cut.normalization[nonzero])
    )
    scaled = np.zeros(cut.anchor.size)
    scaled[nonzero] = (
        np.sign(cut.inward_normal[nonzero])
        * np.sign(cut.normalization[nonzero])
        * np.exp(magnitude - np.max(magnitude))
    )
    return scaled / np.linalg.norm(scaled)


def prune_planar_cuts(
    cuts: Sequence[PlanarCut],
    bounds: Box,
    *,
    parallel_tolerance: float = 1e-10,
    redundancy_tolerance: float = 1e-10,
    detailed: bool = True,
    digit_rounding: int | None = None,
) -> tuple[PlanarCut, ...]:
    """Remove duplicate, dominated, and geometrically redundant half-spaces.

    Parallel half-spaces are reduced analytically. When ``detailed`` is true,
    a bounded linear program checks whether each remaining half-space can be
    violated while satisfying every other one.

    Parameters
    ----------
    cuts : sequence of PlanarCut
        Candidate half-spaces in a common dimension.
    bounds : Box
        Bounded domain used by the redundancy linear programs.
    parallel_tolerance : float
        Maximum Euclidean difference between normalized directions when ``digit_rounding``
        is None. Otherwise direction equality uses decimal rounding instead.
    redundancy_tolerance : float
        Nonnegative threshold tolerance in unit-box projection coordinates.
        Applies to parallel dominance and detailed linear-program checks.
    detailed : bool, default=True
        Enable bounded geometric redundancy checks after parallel pruning.
    digit_rounding : int, optional
        Number of decimal places used to compare normalized directions.
        When supplied, rounded equality replaces ``parallel_tolerance``.
        None uses the direction-difference tolerance.

    Returns
    -------
    tuple of PlanarCut
        Nonzero, nondominated cuts in stable input-derived order.

    Notes
    -----
    Unit-box projection separates physical units from the comparison thresholds.
    Parallel and decimal-rounding tolerances can treat nearby directions as equal.
    Detailed checks minimize each retained projection over the other bounded half-spaces.
    A successful minimum above its threshold establishes redundancy within the configured tolerance.
    Failed solves retain the cut.
    """

    if (
        not np.all(np.isfinite([parallel_tolerance, redundancy_tolerance]))
        or parallel_tolerance < 0
        or redundancy_tolerance < 0
    ):
        raise ValueError("redundancy tolerances must be nonnegative")
    selected: list[PlanarCut] = []
    normalized: list[tuple[FloatArray, float]] = []
    active = np.flatnonzero(bounds.lower < bounds.upper)
    for cut in cuts:
        matrix, values, empty = normalized_halfspaces(
            (cut,), bounds, bounds.lower, active, 0.0, bounds
        )
        if empty:
            # This cut alone excludes the entire bounded domain.
            return (cut,)
        if not matrix.shape[0]:
            continue
        norm = np.linalg.norm(matrix[0])
        unit = matrix[0] / norm
        threshold = float(values[0] / norm)
        parallel_index = next(
            (
                index
                for index, (other_unit, _) in enumerate(normalized)
                if (
                    np.array_equal(
                        np.round(unit, digit_rounding),
                        np.round(other_unit, digit_rounding),
                    )
                    if digit_rounding is not None
                    else np.linalg.norm(unit - other_unit) <= parallel_tolerance
                )
            ),
            None,
        )
        if parallel_index is None:
            selected.append(cut)
            normalized.append((unit, threshold))
        elif threshold > normalized[parallel_index][1] + redundancy_tolerance:
            selected[parallel_index] = cut
            normalized[parallel_index] = (unit, threshold)
    if not detailed or len(selected) <= 1:
        return tuple(selected)

    keep = np.ones(len(selected), dtype=bool)
    for index, (unit, threshold) in enumerate(normalized):
        other_indices = [other for other in range(len(selected)) if other != index and keep[other]]
        if not other_indices:
            continue
        a_ub = -np.stack([normalized[other][0] for other in other_indices])
        b_ub = -np.asarray([normalized[other][1] for other in other_indices])
        result = linprog(
            unit,
            A_ub=a_ub,
            b_ub=b_ub,
            bounds=[(0.0, 1.0)] * active.size,
            method="highs",
        )
        if result.success and float(result.fun) >= threshold - redundancy_tolerance:
            keep[index] = False
    return tuple(cut for cut, retained in zip(selected, keep, strict=True) if retained)


def _classify_planar_geometry(
    cuts: Sequence[PlanarCut],
    bounds: Box,
    points: FloatArray,
) -> BoolArray:
    """Classify points against cuts and design bounds without definition state.

    Parameters
    ----------
    cuts : sequence of PlanarCut
        Retained half-spaces.
    bounds : Box
        Inclusive outer limits in the cut coordinate order.
    points : FloatArray
        Finite matrix with shape ``(n_samples, dimension)``.

    Returns
    -------
    BoolArray
        Row mask satisfying all cuts and bounds. Each projection uses its local rounding allowance.

    Notes
    -----
    Half-space intersection determines membership without using sampled definition labels.
    """

    inside = bounds.classify(points)[0]
    if cuts:
        inside &= np.all(planar_deficits(cuts, points, None) <= 0.0, axis=1)
    return inside


def _detailed_planar_prune(
    cuts: Sequence[PlanarCut],
    bounds: Box,
    evidence: FloatArray,
    *,
    use_only_anchors: bool,
    batch_size: int,
) -> tuple[PlanarCut, ...]:
    """Prune cuts with bounded half-space comparisons.

    Parameters
    ----------
    cuts : sequence of PlanarCut
        Half-spaces considered for sequential redundancy checks.
    bounds : Box
        Domain in which the checks must hold.
    evidence : FloatArray
        Retained inactive input. Finite evidence cannot certify redundancy.
    use_only_anchors : bool
        Retained inactive selector. Every check uses bounded half-space geometry.
    batch_size : int
        Retained inactive control. Each detailed check solves a separate linear program.

    Returns
    -------
    tuple of PlanarCut
        Cuts retained by :func:`prune_planar_cuts` using its default numerical tolerances.

    Notes
    -----
    This helper defines the detailed-check policy shared by growth and updates.
    The linear program tests whether a cut can be violated under the other cuts and box bounds.
    """

    # Finite evidence cannot certify geometric redundancy. Keep these legacy
    # arguments for compatibility while checking the bounded half-spaces.
    del evidence, use_only_anchors, batch_size
    return prune_planar_cuts(cuts, bounds, detailed=True)


@dataclass(frozen=True, slots=True, eq=False)
class PlanarRegion(ImmutableArrayRecord):
    """Candidate region formed by a design box and planar half-space cuts.

    The region is the intersection of ``bounds``, retained-definition bounds,
    and every :class:`PlanarCut`.  ``definition=None`` denotes an uninitialized
    region.  ``measure`` is a repeatable Monte Carlo estimate (local seed
    zero), not an analytic polytope volume.  Redundancy options control cheap
    parallel pruning and periodic bounded linear-program checks while constructing read-only
    replacement regions during update/growth operations.
    A half-space contains one side of a plane. Their intersection forms a convex polytope.
    Monte Carlo volume multiplies sampling-box volume by the observed inside fraction using a fixed
    random seed.

    Attributes
    ----------
    bounds : Box
        Read-only outer design bounds.
    cuts : tuple[PlanarCut, ...]
        Selected or accumulated planar cuts in component order.
    definition : RegionDefinition | None
        Retained region data. ``None`` means the region has not been generated.
    tolerance : float | None
        Nonnegative numerical tolerance. If ``None``, use a default based on the numeric scale.
    measure_samples : int | None
        Monte Carlo row count; ``None`` uses the configured factor times evidence rows.
    sampling_bounds : Box | None
        Axis-aligned lower and upper limits in design-variable order.
    normalize_growth_direction : bool
        If true, scale position-based growth directions by the design-domain
        widths before Euclidean normalization.
    check_redundant_trimming_growth : bool
        If true, prune parallel and geometrically redundant cuts after moving
        them during :meth:`expanded`.
    check_redundant_trimming_update : bool
        If true, honor ``prune_redundant`` during :meth:`updated`; if false,
        append cuts without update-time redundancy pruning.
    check_duplicate_points_growth : bool
        If true, remove duplicate evidence rows after generating grown points
        and cut anchors.
    check_duplicate_points_update : bool
        If true, remove duplicate evidence rows after merging an update with
        prior samples and cut anchors.
    check_redundancy_cadence : int
        Number of update-time pruning events between detailed redundancy
        checks; the counter resets after each detailed-check opportunity.
    perform_detailed_redundancy_check : bool
        If true, run bounded half-space redundancy pruning after the
        cheap cut checks when growth or cadence permits it.
    use_only_other_anchors_in_redundancy_check : bool
        Retained inactive control. Bounded half-space proof does not select
        sample or anchor evidence.
    measure_estimation_factor : int
        Multiplier used to derive the measure-estimation sample count.
    redundancy_digit_rounding_tolerance : int
        Number of decimal places used for cheap normalized-direction equality,
        default ten. This replaces a direction-difference tolerance in that
        pass. Detailed checks use the defaults of :func:`prune_planar_cuts`.
    growth_direction_type : str
        ``plane-direction`` uses the outward cut direction. ``away-from-center`` uses the
        displacement from the inside centroid, in unit-domain or physical coordinates.
    compute_variant_score : bool
        If false, use the largest cut deficit, default false. If true, use
        negative geometric mean of inside margins or Euclidean norm of positive
        outside violations. Both preserve membership; :meth:`classify` combines
        the cut score with the selected box score.
    redundancy_batch_size : int
        Retained inactive control. Half-space proof solves one linear program
        per cut and does not use projection batches.
    redundancy_check_count : int
        Number of completed growth or update checks since the detailed-check cadence restarted.
    trimming_options : PlanarTrimmingOptions
        Read-only validated removal-proposal settings owned by this region.
    """

    bounds: Box
    cuts: tuple[PlanarCut, ...] = ()
    definition: RegionDefinition | None = None
    tolerance: float | None = None
    measure_samples: int | None = None
    sampling_bounds: Box | None = None
    normalize_growth_direction: bool = True
    check_redundant_trimming_growth: bool = False
    check_redundant_trimming_update: bool = True
    check_duplicate_points_growth: bool = False
    check_duplicate_points_update: bool = True
    check_redundancy_cadence: int = 1
    perform_detailed_redundancy_check: bool = True
    use_only_other_anchors_in_redundancy_check: bool = False
    measure_estimation_factor: int = 10
    redundancy_digit_rounding_tolerance: int = 10
    growth_direction_type: str = "plane-direction"
    compute_variant_score: bool = False
    redundancy_batch_size: int = 64
    redundancy_check_count: int = 0
    trimming_options: PlanarTrimmingOptions = field(default_factory=PlanarTrimmingOptions)

    _measure_cache: float | None = field(default=None, init=False, repr=False, compare=False)
    _estimate_cache: dict[tuple[int, int], MeasureEstimate] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
        metadata={"immutable": "opaque"},
    )
    _sampling_cache: Box | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data."""
        _validate_design_bounds(self.bounds)
        if not isinstance(self.trimming_options, PlanarTrimmingOptions):
            raise TypeError("trimming_options must be PlanarTrimmingOptions")
        if self.tolerance is not None and (not np.isfinite(self.tolerance) or self.tolerance < 0):
            raise ValueError("tolerance must be finite and nonnegative or None")
        if self.measure_samples is not None:
            object.__setattr__(
                self,
                "measure_samples",
                _positive_integer(self.measure_samples, "measure_samples"),
            )
        for name in (
            "check_redundancy_cadence",
            "measure_estimation_factor",
            "redundancy_batch_size",
        ):
            object.__setattr__(self, name, _positive_integer(getattr(self, name), name))
        object.__setattr__(
            self,
            "redundancy_digit_rounding_tolerance",
            _integer(
                self.redundancy_digit_rounding_tolerance,
                "redundancy_digit_rounding_tolerance",
            ),
        )
        if self.redundancy_check_count < 0:
            raise ValueError("redundancy_check_count must be nonnegative")
        for name in (
            "normalize_growth_direction",
            "check_redundant_trimming_growth",
            "check_redundant_trimming_update",
            "check_duplicate_points_growth",
            "check_duplicate_points_update",
            "perform_detailed_redundancy_check",
            "use_only_other_anchors_in_redundancy_check",
            "compute_variant_score",
        ):
            object.__setattr__(self, name, _binary_logical(getattr(self, name), name))
        normalized_growth = self.growth_direction_type.casefold().replace("_", "-")
        if normalized_growth not in {"plane-direction", "away-from-center"}:
            raise ValueError("growth_direction_type must be plane-direction or away-from-center")
        object.__setattr__(self, "growth_direction_type", normalized_growth)
        if self.sampling_bounds is not None:
            if self.sampling_bounds.dimension != self.bounds.dimension:
                raise ValueError("sampling bounds and design bounds dimensions differ")
            if np.any(self.sampling_bounds.lower < self.bounds.lower) or np.any(
                self.sampling_bounds.upper > self.bounds.upper
            ):
                raise ValueError("sampling bounds must lie inside design bounds")
        if any(not isinstance(cut, PlanarCut) for cut in self.cuts):
            raise TypeError("cuts must contain PlanarCut records")
        if any(cut.anchor.size != self.bounds.dimension for cut in self.cuts):
            raise ValueError("planar cut dimensions differ from the region")
        if (
            self.definition is not None
            and self.definition.samples.shape[1] != self.bounds.dimension
        ):
            raise ValueError("definition and bounds dimensions differ")

        object.__setattr__(self, "cuts", tuple(self.cuts))
        ImmutableArrayRecord.__post_init__(self)

    @property
    def sampling_box(self) -> Box:
        """Return a proposal box tightened by available cut bounds.

        Returns
        -------
        Box
            Explicit or evidence-derived envelope, tightened by axis-aligned cuts or bounded
            linear programs when those calculations succeed.

        Notes
        -----
        Coordinate extrema of the cut intersection provide a smaller proposal box.
        Failed or unavailable calculations retain the original envelope.
        Membership still tests the cuts, so this fallback does not certify an empty region.
        """
        if self._sampling_cache is not None:
            return self._sampling_cache
        envelope = (
            self.sampling_bounds
            if self.sampling_bounds is not None
            else self.bounds
            if self.definition is None
            else _definition_boxes(self.definition, self.bounds)[0]
        )
        if not self.cuts:
            return envelope
        if all(np.count_nonzero(cut.direction) == 1 for cut in self.cuts):
            lower, upper = envelope.lower.copy(), envelope.upper.copy()
            for cut in self.cuts:
                cut_axis = int(np.flatnonzero(cut.direction)[0])
                if cut.direction[cut_axis] > 0.0:
                    lower[cut_axis] = max(lower[cut_axis], cut.anchor[cut_axis])
                else:
                    upper[cut_axis] = min(upper[cut_axis], cut.anchor[cut_axis])
            if np.any(lower > upper):
                return envelope
            value = Box(lower, upper)
            object.__setattr__(self, "_sampling_cache", value)
            return value
        active = np.flatnonzero(envelope.lower < envelope.upper)
        try:
            matrix, thresholds, empty = normalized_halfspaces(
                self.cuts, envelope, envelope.lower, active, 0.0, self.bounds
            )
        except GeometryUnavailableError:
            return envelope
        if empty or not active.size or not matrix.shape[0]:
            return envelope
        lower_unit, upper_unit = np.zeros(self.bounds.dimension), np.ones(self.bounds.dimension)
        for column, axis in enumerate(active):
            objective = np.eye(active.size)[column]
            limits = [(0.0, 1.0)] * active.size
            low = linprog(objective, A_ub=-matrix, b_ub=-thresholds, bounds=limits, method="highs")
            high = linprog(
                -objective, A_ub=-matrix, b_ub=-thresholds, bounds=limits, method="highs"
            )
            if not low.success or not high.success:
                return envelope
            # Expand the numerical envelope by rounding allowance. The cuts
            # still determine membership; LP rounding cannot exclude a boundary.
            rounding = 10.0 * np.finfo(float).eps
            lower_unit[axis], upper_unit[axis] = (
                np.clip(low.fun - rounding, 0.0, 1.0),
                np.clip(-high.fun + rounding, 0.0, 1.0),
            )
        physical_limits = envelope.interpolate(np.vstack((lower_unit, upper_unit)))
        value = Box(physical_limits[0], physical_limits[1])
        object.__setattr__(self, "_sampling_cache", value)
        return value

    @property
    def active_design(self) -> FloatArray:
        """Return retained definition points currently classified inside.

        Returns
        -------
        FloatArray
            Retained inside evidence with shape ``(n_active, dimension)``.
        """
        if self.definition is None:
            return np.empty((0, self.bounds.dimension), dtype=float)
        return self.definition.samples[self.definition.is_inside]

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
        *,
        distance_to_plane_tolerance: float | None = None,
    ) -> RegionClassification:
        """Classify sample rows against cuts and optional tight bounds.

        ``distance_to_plane_tolerance`` is a nonnegative additive tolerance in
        projected plane coordinates.  If omitted, the configured tolerance or
        a floating-point tolerance for each point-plane pair is used. The
        default uses product magnitudes from that pair. Domain widths and other
        query rows do not set its scale.

        Each cut compares a point's dot product with a plane threshold. Such an inequality defines a
        half-space; retained points satisfy every half-space.

        Parameters
        ----------
        samples : object
            Values with samples on the first axis.
        include_bounding_box : bool
            If true, also restrict membership to the tight box around retained
            definition evidence; if false, apply only outer bounds and cuts.
        distance_to_plane_tolerance : float | None
            Nonnegative additive tolerance in projected plane coordinates.
            Its scale follows the stored cut direction; it need not be a
            physical distance.

        Returns
        -------
        RegionClassification
            Membership mask and one ranking score per row. Nonpositive scores
            identify accepted rows. The configured cut score is combined with
            the selected box score through a maximum.

        Notes
        -----
        Let ``d_j`` be the tolerance-adjusted deficit for cut j. With
        ``compute_variant_score=False``, the cut score is ``max(d_j)``.
        With true, inside rows use the negative geometric mean of margins
        ``-d_j``. Outside rows use the Euclidean norm of positive ``d_j`` values.
        See :func:`designopt.core.evaluation.deficit_to_label_score`.
        Both modes require every cut deficit to be nonpositive. The selected
        box also constrains membership and the final score. Cut scaling and
        the box maximum mean scores need not be physical distances.
        """
        points = _points(samples, self.bounds.dimension)
        include_bounding_box = _strict_logical(include_bounding_box, "include_bounding_box")
        if self.definition is None and not self.cuts:
            return RegionClassification(*self.sampling_box.classify(points))
        tolerance: float | None
        if distance_to_plane_tolerance is not None:
            tolerance = float(distance_to_plane_tolerance)
            if not np.isfinite(tolerance) or tolerance < 0:
                raise ValueError("distance_to_plane_tolerance must be finite and nonnegative")
        elif self.tolerance is not None:
            tolerance = self.tolerance
        else:
            tolerance = None
        definition_box = self.sampling_box
        if not self.cuts:
            inside, score = (definition_box if include_bounding_box else self.bounds).classify(
                points
            )
            return RegionClassification(inside, score)
        distances = planar_deficits(self.cuts, points, tolerance)
        if self.compute_variant_score:
            inside, score = deficit_to_label_score(distances)
        else:
            score = np.max(distances, axis=1)
            inside = score <= 0
        bounding_box = definition_box if include_bounding_box else self.bounds
        bounds_inside, bounds_score = bounding_box.classify(points)
        inside &= bounds_inside
        score = np.maximum(score, bounds_score)
        return RegionClassification(inside, score)

    def generated(
        self,
        samples: object,
        trimming_information: Sequence[PlanarCut] | None = None,
    ) -> PlanarRegion:
        """Replace cuts and definition evidence in a new read-only region.

        Prior cuts and evidence are discarded. Cut anchors contribute shape
        evidence to the new definition; redundancy-check cadence restarts.

        Parameters
        ----------
        samples : object
            Values with samples on the first axis.
        trimming_information : Sequence[PlanarCut] | None
            Planar cuts for the new region. ``None`` applies no cuts.

        Returns
        -------
        PlanarRegion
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
        shape = _shape_definition(points, labels, [cut.anchor for cut in cuts])
        return replace(provisional, definition=RegionDefinition(points, labels, shape))

    def generate_candidate_space(
        self,
        samples: object,
        trimming_information: Sequence[PlanarCut] | None = None,
    ) -> PlanarRegion:
        """Compatibility spelling for :meth:`generated`.

        Parameters
        ----------
        samples : object
            Values with samples on the first axis.
        trimming_information : Sequence[PlanarCut] | None
            Planar cuts for the new region. ``None`` applies no cuts.

        Returns
        -------
        PlanarRegion
            New planar region with retained samples and geometric labels in its definition.
        """

        return self.generated(samples, trimming_information)

    def update_candidate_space(
        self,
        samples: object,
        is_inside: object | None = None,
        trimming_information: Sequence[PlanarCut] | None = None,
    ) -> PlanarRegion:
        """Return a new read-only region with updated samples and cuts.

        Parameters
        ----------
        samples : object
            Values with samples on the first axis.
        is_inside : object | None
            Planar geometry determines labels from cuts; supplied labels do
            not replace geometric membership.
        trimming_information : Sequence[PlanarCut] | None
            Additional planar cuts. ``None`` adds no cuts.

        Returns
        -------
        PlanarRegion
            New read-only region containing the supplied cuts and sample evidence.
        """

        points = _points(samples, self.bounds.dimension)
        if is_inside is not None:
            _binary_labels(is_inside, points.shape[0])
        supplied = () if trimming_information is None else tuple(trimming_information)
        definition = RegionDefinition(points, np.ones(points.shape[0], dtype=bool))
        return self.updated(supplied, definition)

    def updated(
        self,
        cuts: Sequence[PlanarCut],
        definition: RegionDefinition | None = None,
        *,
        prune_redundant: bool = True,
        parallel_tolerance: float = 1e-10,
        redundancy_tolerance: float = 1e-10,
        detailed_redundancy: bool = True,
    ) -> PlanarRegion:
        """Return a planar region with new cuts and refreshed evidence.

        Parameters
        ----------
        cuts : Sequence[PlanarCut]
            Additional planar cuts in input order.
        definition : RegionDefinition | None
            Evidence associated with the new cuts; ``None`` supplies no new points.
        prune_redundant : bool
            Whether to discard cuts made redundant by the combined geometry.
        parallel_tolerance : float
            Accepted direction-difference tolerance. The cheap update pass
            always uses ``redundancy_digit_rounding_tolerance`` decimal places,
            so this value does not determine its direction comparisons.
        redundancy_tolerance : float
            Threshold tolerance for cheap parallel dominance in unit-box
            projection coordinates. Detailed checks use the default 1e-10
            tolerances of :func:`prune_planar_cuts`, not this value.
        detailed_redundancy : bool
            Whether cadence-triggered pruning may run the detailed check.

        Returns
        -------
        PlanarRegion
            Read-only region containing the retained cuts and merged evidence.

        Notes
        -----
        Cheap pruning compares directions after decimal rounding. Replace a
        matching cut only if the new threshold exceeds its stored threshold by
        more than ``redundancy_tolerance``. Cadence and
        ``perform_detailed_redundancy_check`` control the detailed opportunity.
        That separate pass uses bounded half-space linear programs with default
        parallel and redundancy tolerances of 1e-10 and no decimal rounding.
        Finite sample evidence does not certify a cut as redundant.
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
            combined = prune_planar_cuts(
                combined,
                self.bounds,
                parallel_tolerance=parallel_tolerance,
                redundancy_tolerance=redundancy_tolerance,
                detailed=False,
                digit_rounding=self.redundancy_digit_rounding_tolerance,
            )
            check_count += 1
            run_detailed = check_count >= self.check_redundancy_cadence
            if run_detailed:
                check_count = 0
                if detailed_redundancy and self.perform_detailed_redundancy_check:
                    combined = _detailed_planar_prune(
                        combined,
                        self.bounds,
                        evidence,
                        use_only_anchors=self.use_only_other_anchors_in_redundancy_check,
                        batch_size=self.redundancy_batch_size,
                    )
        provisional = replace(
            self,
            cuts=combined,
            definition=RegionDefinition(evidence, np.ones(evidence.shape[0], dtype=bool)),
            sampling_bounds=self.sampling_box,
            redundancy_check_count=check_count,
        )
        labels = provisional.classify(evidence, include_bounding_box=False).is_inside
        shape = _shape_definition(evidence, labels, [cut.anchor for cut in combined])
        return replace(provisional, definition=RegionDefinition(evidence, labels, shape))

    def initialize_from_box(self, initial_box: Box) -> PlanarRegion:
        """Initialize a separate region from a bounded local proposal box.

        Parameters
        ----------
        initial_box : Box
            Initial local envelope contained within the outer design domain.

        Returns
        -------
        PlanarRegion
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
        return planar_trimming_candidates(
            samples,
            remove_index,
            is_keep,
            reference_designs=self.trimming_options.reference_designs,
            trimming_slack=self.trimming_options.trimming_slack,
            consider_only_keep_in_slack=self.trimming_options.consider_only_keep_in_slack,
            normalize_variables=self.trimming_options.normalize_variables,
            tolerance=self.trimming_options.tolerance,
            maximum_candidates=self.trimming_options.maximum_candidates,
        )

    def apply_trimming(
        self, samples: object, is_inside: object, information: Sequence[object]
    ) -> PlanarRegion:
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
        PlanarRegion
            Updated region with the same validated configuration.

        Notes
        -----
        Selected half-spaces intersect the existing region. Membership is recomputed from geometry,
        because finite row labels cannot define membership between samples.
        """
        if not all(isinstance(item, PlanarCut) for item in information):
            raise TypeError("information must contain PlanarCut payloads")
        cuts = tuple(item for item in information if isinstance(item, PlanarCut))
        return self.update_candidate_space(samples, is_inside, cuts)

    def expanded(self, growth_rate: float) -> PlanarRegion:
        """Move cuts and evidence outward within the read-only design bounds.

        Parameters
        ----------
        growth_rate : float
            Nonnegative step in unit-domain coordinates after direction normalization.

        Returns
        -------
        PlanarRegion
            New read-only region expanded within its design bounds.

        Notes
        -----
        The outward direction is the negative of each cut's retained direction.
        The alternative policy moves anchors away from the inside centroid.
        Anchor movement uses domain-scaled steps and keeps each cut normal unchanged.
        Evidence moves away from the same centroid. Clipping keeps all movement within the domain.
        """
        if not np.isfinite(growth_rate) or growth_rate < 0:
            raise ValueError("growth_rate must be nonnegative and finite")
        if growth_rate == 0:
            return self
        grown_envelope = grow_box(self.sampling_box, self.bounds, growth_rate)
        if self.definition is None:
            # Numeric box and point seeds have a real, expandable envelope.
            return replace(self, sampling_bounds=grown_envelope)
        active = self.active_design
        center_unit = (
            np.mean(self.bounds.unit_coordinates(active), axis=0)
            if active.shape[0]
            else np.full(self.bounds.dimension, 0.5)
        )
        center = self.bounds.interpolate(center_unit[None, :])[0]
        retained = tuple(cut for cut in self.cuts if cut_restricts_box(cut, self.bounds))
        anchor_points = (
            np.vstack([cut.anchor for cut in retained])
            if retained
            else np.empty((0, self.bounds.dimension))
        )
        anchor_unit = self.bounds.unit_coordinates(anchor_points)
        if np.any(~np.isfinite(anchor_unit)):
            raise GeometryUnavailableError(
                "planar growth coordinates are unavailable", status="arithmetic-unavailable"
            )
        if self.growth_direction_type == "plane-direction":
            anchor_direction = unit_directions(
                np.vstack([-cut.direction for cut in retained])
                if retained
                else np.empty((0, self.bounds.dimension))
            )
        elif self.normalize_growth_direction:
            anchor_direction = unit_directions(anchor_unit - center_unit)
        else:
            anchor_direction = displacement_directions(anchor_points, center)
        moved_anchors = self.bounds.interpolate(
            np.clip(anchor_unit + growth_rate * anchor_direction, 0.0, 1.0)
        )
        grown_all = tuple(
            PlanarCut(
                moved_anchors[index],
                cut.inward_normal,
                cut.normalization,
            )
            for index, cut in enumerate(retained)
        )
        grown = tuple(cut for cut in grown_all if cut_restricts_box(cut, self.bounds))
        if self.check_redundant_trimming_growth:
            grown = prune_planar_cuts(
                grown,
                self.bounds,
                detailed=False,
                digit_rounding=self.redundancy_digit_rounding_tolerance,
            )
            if self.perform_detailed_redundancy_check:
                grown = _detailed_planar_prune(
                    grown,
                    self.bounds,
                    self.definition.samples,
                    use_only_anchors=self.use_only_other_anchors_in_redundancy_check,
                    batch_size=self.redundancy_batch_size,
                )
        sample_unit = self.bounds.unit_coordinates(self.definition.samples)
        unit = (
            unit_directions(sample_unit - center_unit)
            if self.normalize_growth_direction
            else displacement_directions(self.definition.samples, center)
        )
        moved = self.bounds.interpolate(np.clip(sample_unit + growth_rate * unit, 0.0, 1.0))
        evidence = np.vstack(
            (
                self.definition.samples,
                moved,
                *(cut.anchor[None, :] for cut in grown),
            )
        )
        if self.check_duplicate_points_growth:
            evidence = np.unique(evidence, axis=0)
        provisional = replace(
            self,
            cuts=grown,
            definition=RegionDefinition(evidence, np.ones(evidence.shape[0], dtype=bool)),
            sampling_bounds=grown_envelope,
        )
        labels = provisional.classify(evidence, include_bounding_box=False).is_inside
        shape = _shape_definition(evidence, labels, [cut.anchor for cut in grown])
        return replace(provisional, definition=RegionDefinition(evidence, labels, shape))

    def convex_hull(
        self,
        tolerance: float = 1e-9,
        fixed_variables: object | None = None,
        *,
        maximum_candidates: int | None = 100_000,
    ) -> tuple[FloatArray, IntArray, float | None]:
        """Reconstruct the clipped convex region, optionally at a fixed slice.

        Parameters
        ----------
        tolerance : float
            Nonnegative dimensionless plane tolerance after unit-box normalization.
            Box boundaries use a separate machine-precision tolerance.
        fixed_variables : object | None
            One value per coordinate. NaN selects a free coordinate. Returned
            vertices contain only free coordinates.
        maximum_candidates : int | None
            Limit on plane intersections examined; ``None`` disables the guard.

        Returns
        -------
        tuple[FloatArray, IntArray, float | None]
            Free-coordinate vertices, facet indices, and measure in that
            free-coordinate space. An empty region has empty arrays and zero
            measure. A nonempty slice with fewer dimensions also has zero
            measure. Undefined geometry has ``None`` measure. Candidate-budget or
            arithmetic limits raise :class:`GeometryUnavailableError`;
            :meth:`convex_hull_evidence` reports limits without discarding the
            candidate.

        Notes
        -----
        Reconstruction uses unit-box coordinates. Let d count free coordinates
        with nonzero proposal width. At a bounded-polytope vertex, d independent
        boundary equations fix those coordinates. Enumerate d-plane combinations,
        skip rank-deficient systems, and retain intersections satisfying every
        half-space and box bound. With m remaining planes, this can require
        ``m choose d`` intersections. ``maximum_candidates`` bounds that work.
        Cuts satisfied throughout the proposal box are removed before counting.
        Physical units therefore do not determine rank or feasibility.

        Measure uses all returned free coordinates, not the slice's intrinsic
        dimension. A line with two free coordinates has zero area. Fixing one
        coordinate can instead return its length in one free coordinate.
        A feasible fully fixed slice returns one point with zero coordinates
        and measure one, the zero-dimensional counting convention. An infeasible
        fixed slice remains empty with measure zero.
        """

        if self.definition is None:
            return (
                np.empty((0, self.bounds.dimension), dtype=float),
                np.empty((0, self.bounds.dimension), dtype=int),
                None,
            )
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        if maximum_candidates is not None and (
            isinstance(maximum_candidates, bool)
            or not isinstance(maximum_candidates, int)
            or maximum_candidates < 1
        ):
            raise ValueError("maximum_candidates must be a positive integer or None")
        fixed = (
            np.full(self.bounds.dimension, np.nan)
            if fixed_variables is None
            else np.asarray(fixed_variables, dtype=float).reshape(-1)
        )
        if fixed.shape != (self.bounds.dimension,):
            raise ValueError("fixed_variables must contain one value per design variable")
        fixed_mask = ~np.isnan(fixed)
        if np.any(fixed[fixed_mask] < self.bounds.lower[fixed_mask]) or np.any(
            fixed[fixed_mask] > self.bounds.upper[fixed_mask]
        ):
            raise ValueError("fixed variables must lie inside candidate-region bounds")
        free = np.flatnonzero(~fixed_mask)
        effective_bounds = (
            self.sampling_bounds
            if self.sampling_bounds is not None
            else _definition_boxes(self.definition, self.bounds)[0]
        )
        empty_points = np.empty((0, free.size), dtype=float)
        empty_facets = np.empty((0, free.size), dtype=int)
        if np.any(fixed[fixed_mask] < effective_bounds.lower[fixed_mask]) or np.any(
            fixed[fixed_mask] > effective_bounds.upper[fixed_mask]
        ):
            return empty_points, empty_facets, 0.0
        origin = effective_bounds.lower.copy()
        origin[fixed_mask] = fixed[fixed_mask]
        active = np.flatnonzero(~fixed_mask & (effective_bounds.lower < effective_bounds.upper))
        reduced, values, empty = normalized_halfspaces(
            self.cuts, effective_bounds, origin, active, tolerance, self.bounds
        )
        if empty:
            return empty_points, empty_facets, 0.0
        if active.size == 0:
            return origin[free][None, :], empty_facets, 1.0 if free.size == 0 else 0.0
        number_planes = reduced.shape[0]
        matrix = np.vstack((reduced, np.eye(active.size), -np.eye(active.size)))
        rhs = np.r_[values, np.zeros(active.size), -np.ones(active.size)]
        vertices: list[FloatArray] = []
        from itertools import combinations

        if (
            maximum_candidates is not None
            and comb(matrix.shape[0], active.size) > maximum_candidates
        ):
            raise GeometryUnavailableError(
                "convex hull exceeds maximum_candidates", status="work-limit"
            )
        bound_tolerance = 10.0 * np.finfo(float).eps
        for selected in combinations(range(matrix.shape[0]), active.size):
            equality = matrix[np.asarray(selected)]
            if np.linalg.matrix_rank(equality) < active.size:
                continue
            point = np.linalg.solve(equality, rhs[np.asarray(selected)])
            if np.any(~np.isfinite(point)):
                raise GeometryUnavailableError(
                    "planar intersection arithmetic is unavailable", status="arithmetic-unavailable"
                )
            if (
                np.all(point >= -bound_tolerance)
                and np.all(point <= 1.0 + bound_tolerance)
                and np.all(matrix[:number_planes] @ point >= values - tolerance)
            ):
                vertices.append(np.clip(point, 0.0, 1.0))
        if not vertices:
            return empty_points, empty_facets, 0.0
        unit = np.unique(np.vstack(vertices), axis=0)
        full_unit = np.zeros((unit.shape[0], self.bounds.dimension))
        full_unit[:, active] = unit
        physical = effective_bounds.interpolate(full_unit)
        physical[:, fixed_mask] = fixed[fixed_mask]
        points = physical[:, free]
        if active.size == 1:
            order = np.argsort(unit[:, 0])
            points, unit = points[order], unit[order]
            index = np.arange(points.shape[0], dtype=int).reshape(-1, 1)
            length = Box(points[0], points[-1]).measure if free.size == 1 else 0.0
            return points, index, length
        if unit.shape[0] <= active.size or np.linalg.matrix_rank(unit - unit[0]) < active.size:
            return points, empty_facets, 0.0
        try:
            hull = ConvexHull(unit)
        except QhullError as error:
            raise GeometryUnavailableError(
                "planar hull arithmetic is unavailable", status="arithmetic-unavailable"
            ) from error
        used = np.unique(hull.simplices)
        hull_points = points[used]
        remap = np.empty(points.shape[0], dtype=int)
        remap[used] = np.arange(used.size)
        measure = float(
            hull.volume * Box(effective_bounds.lower[free], effective_bounds.upper[free]).measure
        )
        return hull_points, remap[hull.simplices], measure

    def convex_hull_evidence(
        self,
        tolerance: float = 1e-9,
        fixed_variables: object | None = None,
        *,
        maximum_candidates: int | None = 100_000,
    ) -> PlanarHullEvidence:
        """Return geometry and completion status while retaining this candidate.

        Completed empty regions have zero
        measure. Limits produce ``None`` vertices, facets, and measure, with an
        explicit status. Invalid arguments still raise validation errors.

        Parameters
        ----------
        tolerance : float
            Nonnegative plane tolerance after unit-box normalization.
        fixed_variables : object or None
            One value per coordinate. NaN marks a free coordinate.
        maximum_candidates : int or None
            Positive intersection-count cap. ``None`` removes this cap.

        Returns
        -------
        PlanarHullEvidence
            Reconstruction arrays, measure, completion flag, and explicit status.
            Undefined geometry has ``None`` arrays and ``undefined`` status.

        Notes
        -----
        Reconstruction delegates to :meth:`convex_hull`. This reporting boundary converts
        geometry limits into evidence while retaining the usable candidate region.
        """
        if self.definition is None:
            return PlanarHullEvidence(None, None, None, False, "undefined")
        try:
            vertices, simplices, measure = self.convex_hull(
                tolerance, fixed_variables, maximum_candidates=maximum_candidates
            )
        except GeometryUnavailableError as error:
            return PlanarHullEvidence(None, None, None, False, error.status)
        return PlanarHullEvidence(vertices, simplices, measure, True, "complete")

    def get_convex_hull(
        self,
        tolerance: float = 1e-9,
        fixed_variables: object | None = None,
    ) -> tuple[FloatArray, IntArray, float | None]:
        """Compatibility spelling for :meth:`convex_hull`.

        Parameters
        ----------
        tolerance : float
            Nonnegative dimensionless plane tolerance after unit-box normalization.
        fixed_variables : object | None
            Optional variable values used to lift a lower-dimensional hull.

        Returns
        -------
        tuple[FloatArray, IntArray, float | None]
            Hull vertices, remapped simplex indices, and geometric measure;
            the measure is ``None`` when unavailable.
        """

        return self.convex_hull(tolerance, fixed_variables)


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
        One finite rejected vector with shape ``(dimension,)``.
    keep : object
        Finite retained reference matrix with shape ``(n_keep, dimension)``.
    slack : float
        Interpolation fraction between rejected and retained boundary evidence.

    Returns
    -------
    tuple[PlanarCut, ...]
        Candidate separating half-spaces. Costs are assigned independently by
        the configured cut-ranking strategy.

    Raises
    ------
    TrimmingGeometryUnavailableError
        A common coordinate scale cannot preserve nonzero finite input values.

    Notes
    -----
    Wide coordinates use a common power-of-two scale before differences and
    means. The normal-to-scale ratio preserves the physical half-space.
    Each retained row and the retained centroid define a direction from the rejected point.
    The anchor interpolates along that direction. A proposal can exclude other retained rows;
    selection must examine the resulting geometry.
    """

    rejected = as_float_array(remove, name="remove")
    retained = as_float_array(keep, name="keep")
    if rejected.ndim != 1 or retained.ndim != 2 or retained.shape[1] != rejected.size:
        raise ValueError("remove/keep dimensions differ")
    if not 0 <= slack <= 1:
        raise ValueError("slack must lie in [0, 1]")
    if retained.shape[0] == 0:
        return ()
    frame, coordinate_exponent = _trimming_frame(np.vstack((rejected[None, :], retained)))
    rejected, retained = frame[0], frame[1:]
    center = np.mean(retained, axis=0)
    references = np.vstack((retained, center[None, :]))
    scale = np.ptp(retained, axis=0)
    scale = np.where(scale != 0, scale, np.ldexp(1.0, -coordinate_exponent))
    cuts: list[PlanarCut] = []
    for reference in references:
        normal = reference - rejected
        if not np.any(normal != 0):
            continue
        anchor = np.ldexp(rejected * slack + reference * (1 - slack), coordinate_exponent)
        cuts.append(PlanarCut(anchor, normal, scale))
    return tuple(cuts)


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
    maximum_candidates: int | None = None,
) -> tuple[BoolArray, tuple[PlanarCut, ...]]:
    """Construct planar removal masks and cuts from labeled samples.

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
    reference_designs : str
        ``all`` uses all n rows except the target. ``keep``, the default, uses
        preferred keep rows. ``boundary`` and ``boundary-center`` use kept
        coordinate minima/maxima. ``center`` uses only their centroid, the
        coordinate-wise mean. Every mode appends that centroid. See the table
        below for candidate counts and search breadth.
    trimming_slack : float
        Fraction in [0, 1], default 0.5. Zero uses the full allowed displacement
        to limiting retained-side evidence; 0.5 uses half; one leaves the anchor
        at the target. This is not interpolation to the centroid.
    consider_only_keep_in_slack : bool
        If true, only preferred keep rows limit plane displacement, default
        true. Otherwise every retained-side row may limit it. The target itself
        can then limit displacement and remain retained.
    normalize_variables : bool
        If true, divide planar distances by the retained rows' per-variable
        spans before constructing and positioning the cuts, default true.
        Equal fractions of nonzero ranges receive equal weight. This can change
        normals, ranking, and retained geometry. A zero span uses physical scale
        one; normalization is a scientific weighting choice as well as scaling.
    tolerance : float | None
        Nonnegative numerical tolerance. If ``None``, use a default based on the numeric scale.
    maximum_candidates : int | None
        Optional proposal-count budget, checked before generating reference arrays.
        None permits any proposal count.

    Returns
    -------
    tuple[BoolArray, tuple[PlanarCut, ...]]
        Removal matrix with shape ``(n_samples, n_cuts)`` and aligned planar cuts.
        True marks a removed sample, whether preferred keep evidence or the
        target. Inspect target removal and preferred-row loss for each column.
        Coincident references can produce zero columns without an arithmetic failure.

    Raises
    ------
    TrimmingGeometryUnavailableError
        Finite arithmetic cannot preserve proposal coordinates or directions.
    ValueError
        Samples or settings are invalid, or the proposal count exceeds ``maximum_candidates``.

    Notes
    -----
    A common binary scale prevents overflow in wide coordinate differences and
    means. Binary factors then form normalized directions and slack distances.
    This representation preserves the selected variable normalization and
    reference policy. Unavailable arithmetic cannot mean an empty proposal.
    Normals point from the target toward reference rows. For each normal,
    limiting evidence supplies the nearest allowed retained-side projection,
    with the configured distance offset. Anchor displacement is that allowed
    distance times ``1 - trimming_slack``. If no limiting projection is
    available, displacement is zero. Slack one leaves the target on the plane;
    inclusive planar membership retains it. Other allowed evidence can also
    prevent target removal. Positive projected deficits mark removal.

    The reference modes have these candidate-count upper bounds. Here n is the
    sample count, k is the preferred keep count, and d is the dimension.

    ================= ============================== =====================
    Mode              References before centroid     Candidate upper bound
    ================= ============================== =====================
    all               Every row except target        n
    keep              Preferred keep rows            k + 1
    boundary          Kept coordinate extrema        min(2*d, k) + 1
    boundary-center   Kept coordinate extrema        min(2*d, k) + 1
    center            None                           1
    ================= ============================== =====================

    Coordinate extrema select one row attaining each kept minimum or maximum.
    They do not enumerate a complete geometric boundary. The centroid is always
    appended, so both boundary spellings currently use the same evidence.
    Coincident references can reduce the actual count. More references require
    more sample-by-proposal comparisons and can reveal a different retained
    half-space. Restricted modes save work but can miss useful cuts. Even all
    examines only these sample-derived directions, not every possible plane.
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
    if not isinstance(consider_only_keep_in_slack, bool) or not isinstance(
        normalize_variables, bool
    ):
        raise TypeError("slack and normalization switches must be bool")

    settings = PlanarTrimmingOptions(
        reference_designs,
        trimming_slack,
        consider_only_keep_in_slack,
        normalize_variables,
        tolerance,
        maximum_candidates,
    )
    mode = settings.reference_designs
    reference_count = (
        points.shape[0] - 1
        if mode == "all"
        else int(np.count_nonzero(keep))
        if mode == "keep"
        else min(2 * points.shape[1], int(np.count_nonzero(keep)))
        if mode in {"boundary", "boundary-center"}
        else 0
    ) + 1
    if maximum_candidates is not None and reference_count > maximum_candidates:
        raise ValueError("trimming proposals exceed maximum_candidates")
    points, coordinate_exponent = _trimming_frame(points)
    retained = points[keep]
    scale = np.ptp(retained, axis=0) if normalize_variables else np.ones(points.shape[1])
    zero_scale = np.ldexp(1.0, -coordinate_exponent) if normalize_variables else 1.0
    scale = np.where(scale != 0, scale, zero_scale)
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
    terms, _ = _weighted_terms(
        references, np.broadcast_to(remove, references.shape), np.ones(remove.size), scale
    )
    normals = unit_directions(terms[np.any(terms != 0.0, axis=1)])
    if points.shape[1] == 1:
        normals = np.unique(np.sign(normals), axis=0)
    if normals.shape[0] == 0:
        return np.empty((points.shape[0], 0), dtype=bool), ()

    terms, exponents = _weighted_terms(
        np.broadcast_to(remove, points.shape), points, np.ones(remove.size), scale
    )
    projection_exponent = int(np.max(exponents))
    distance = np.ldexp(terms, exponents[:, None] - projection_exponent)
    dot_product = distance @ normals.T
    if tolerance is None:
        maximum = float(np.max(np.abs(distance))) if distance.size else 0.0
        offset = 10 * abs(float(np.spacing(maximum)))
    else:
        offset = float(tolerance)
        if not np.isfinite(offset):
            raise ValueError("tolerance must be finite or None")
        # Unnormalized working distances carry the common coordinate scale.
        with np.errstate(over="ignore", under="ignore"):
            offset = float(
                np.ldexp(
                    offset,
                    -projection_exponent - (coordinate_exponent if not normalize_variables else 0),
                )
            )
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
        # Form the displacement through binary factors before applying its
        # exponent. A large projection can multiply a small coordinate scale.
        a, a_exp = np.frexp(normals)
        b, b_exp = np.frexp(scale)
        c, c_exp = np.frexp(displacement[:, None])
        with np.errstate(over="ignore", under="ignore"):
            shift = np.ldexp(a * b * c, a_exp + b_exp + c_exp + projection_exponent)
            anchors += shift
    with np.errstate(over="ignore", under="ignore"):
        anchors = np.ldexp(anchors, coordinate_exponent)
        physical_normals = (
            np.ldexp(normals, -coordinate_exponent) if normalize_variables else normals
        )
    if np.any(~np.isfinite(anchors)) or np.any((normals != 0.0) & (physical_normals == 0.0)):
        raise TrimmingGeometryUnavailableError("planar trimming arithmetic is unavailable")
    cuts = tuple(
        PlanarCut(anchor, normal, scale)
        for anchor, normal in zip(anchors, physical_normals, strict=True)
    )
    # Physical normals and working scales encode the original physical plane.
    return np.asarray(dot_product > 0, dtype=bool), cuts
