"""Represent candidate regions with a design box and planar cuts.

Membership requires each point to satisfy every retained half-space and the applicable bounds.
Cut normals define the retained side of each plane. Growth moves the boundaries within the outer
design domain.
Redundancy checks remove cuts only under the configured proof procedure.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import comb

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from designopt.core import deficit_to_label_score
from designopt.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray, as_vector
from designopt.core.geometry import Box, grow_box

from .base import (
    MEASURE_ESTIMATION_SEED,
    MeasureEstimate,
    RegionClassification,
    RegionDefinition,
    _binary_labels,
    _binary_logical,
    _definition_boxes,
    _estimate_measure,
    _integer,
    _points,
    _positive_integer,
    _shape_definition,
    _strict_logical,
    _validate_design_bounds,
    _validate_initial_box,
)
from .trimming import PlanarTrimmingOptions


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
        Finite, nonzero plane normal directed toward the retained half-space.
    normalization : FloatArray
        Finite per-dimension scale factors used when evaluating signed distances.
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
    parallel_tolerance, redundancy_tolerance : float
        Nonnegative numerical tolerances.
    detailed : bool, default=True
        Enable bounded geometric redundancy checks after parallel pruning.
    digit_rounding : int, optional
        Decimal rounding applied for compatibility before comparison.

    Returns
    -------
    tuple of PlanarCut
        Nonzero, nondominated cuts in stable input-derived order.
    """

    if (
        not np.all(np.isfinite([parallel_tolerance, redundancy_tolerance]))
        or parallel_tolerance < 0
        or redundancy_tolerance < 0
    ):
        raise ValueError("redundancy tolerances must be nonnegative")
    selected: list[PlanarCut] = []
    normalized: list[tuple[FloatArray, float]] = []
    for cut in cuts:
        unit = _unit_cut_direction(cut)
        threshold = float(cut.anchor @ unit)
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
            bounds=list(zip(bounds.lower, bounds.upper, strict=True)),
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
    """Classify points against cuts and design bounds without definition state."""

    inside = bounds.classify(points)[0]
    if cuts:
        deficits = np.column_stack([cut.threshold - points @ cut.direction for cut in cuts])
        inside &= np.all(deficits <= 10 * np.finfo(float).eps, axis=1)
    return inside


def _detailed_planar_prune(
    cuts: Sequence[PlanarCut],
    bounds: Box,
    evidence: FloatArray,
    *,
    use_only_anchors: bool,
    batch_size: int,
) -> tuple[PlanarCut, ...]:
    """Prune only cuts certified redundant over the bounded region."""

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
    parallel pruning and periodic detailed projection checks while constructing read-only
    replacement regions during update/growth operations.
    A half-space contains one side of a plane. Their intersection forms a convex polytope.
    Monte Carlo volume multiplies sampling-box volume by the observed inside fraction using a fixed
    random seed.

    Attributes
    ----------
    bounds : Box
        Read-only outer design bounds.
    cuts : tuple[PlanarCut, ...]
        Selected or accumulated planar/corner cuts in component order.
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
        If true, run geometric point-to-plane redundancy pruning after the
        cheap cut checks when growth or cadence permits it.
    use_only_other_anchors_in_redundancy_check : bool
        If true, use cut anchors rather than all retained evidence as movable
        points in the detailed redundancy check.
    measure_estimation_factor : int
        Multiplier used to derive the measure-estimation sample count.
    redundancy_digit_rounding_tolerance : int
        Numerical tolerance used for redundancy digit rounding comparisons.
    growth_direction_type : str
        Strategy identifier selecting the growth direction type behavior.
    compute_variant_score : bool
        Convert geometric deficits to the standard variant score. Otherwise use the largest
        geometric deficit.
    redundancy_batch_size : int
        Positive number of projection rows processed in each detailed redundancy-check batch.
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
        """Return explicit sampling bounds or the tight definition box.

        Returns
        -------
        Box
            Explicit proposal limits, or bounds inferred from retained evidence.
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
        matrix = -np.vstack([cut.direction for cut in self.cuts])
        thresholds = -np.asarray([cut.threshold for cut in self.cuts])
        lower, upper = envelope.lower.copy(), envelope.upper.copy()
        for axis in range(self.bounds.dimension):
            objective = np.eye(self.bounds.dimension)[axis]
            limits = list(zip(envelope.lower, envelope.upper, strict=True))
            low = linprog(objective, A_ub=matrix, b_ub=thresholds, bounds=limits, method="highs")
            high = linprog(-objective, A_ub=matrix, b_ub=thresholds, bounds=limits, method="highs")
            if not low.success or not high.success:
                return envelope
            lower[axis], upper[axis] = max(lower[axis], low.fun), min(upper[axis], -high.fun)
        value = Box(lower, upper)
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
        a scale-aware floating-point tolerance is used.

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
            Numerical tolerance used for distance to plane comparisons.

        Returns
        -------
        RegionClassification
            Planar-cut membership mask and worst cut residual per sample row.
        """
        points = _points(samples, self.bounds.dimension)
        include_bounding_box = _strict_logical(include_bounding_box, "include_bounding_box")
        if self.definition is None and not self.cuts:
            return RegionClassification(*self.sampling_box.classify(points))
        tolerance: float | FloatArray
        if distance_to_plane_tolerance is not None:
            tolerance = float(distance_to_plane_tolerance)
            if not np.isfinite(tolerance) or tolerance < 0:
                raise ValueError("distance_to_plane_tolerance must be finite and nonnegative")
        elif self.tolerance is not None:
            tolerance = self.tolerance
        else:
            # The cut's declared normalization fixes the arithmetic scale.
            tolerance = (
                np.asarray(
                    [
                        10 * np.finfo(float).eps * float(np.sum(np.abs(cut.direction)))
                        for cut in self.cuts
                    ]
                )
                if self.cuts
                else np.empty(0)
            )
        definition_box = self.sampling_box
        if not self.cuts:
            inside, score = (definition_box if include_bounding_box else self.bounds).classify(
                points
            )
            return RegionClassification(inside, score)
        distances = (
            np.column_stack([(cut.anchor - points) @ cut.direction for cut in self.cuts])
            - tolerance
        )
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
            Candidate-space record containing the generated region and diagnostics.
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
            Trimming data used by ``update_candidate_space``.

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
            Selected or accumulated planar/corner cuts in component order.
        definition : RegionDefinition | None
            Evidence associated with the new cuts; ``None`` supplies no new points.
        prune_redundant : bool
            Whether to discard cuts made redundant by the combined geometry.
        parallel_tolerance : float
            Absolute tolerance used to identify parallel planar cuts.
        redundancy_tolerance : float
            Numerical feasibility tolerance used by redundancy checks.
        detailed_redundancy : bool
            Whether cadence-triggered pruning may run the detailed check.

        Returns
        -------
        PlanarRegion
            Read-only region containing the retained cuts and merged evidence.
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
                self.definition.samples,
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
        from .trimming import planar_trimming_candidates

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
            maximum_work_bytes=self.trimming_options.maximum_work_bytes,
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
            Membership labels after the selected removals.
        information : sequence of object
            Geometry data returned by this region's previous proposal operation.

        Returns
        -------
        PlanarRegion
            Updated region with the same validated configuration.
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
            Nonnegative expansion amount interpreted by the concrete region type.

        Returns
        -------
        PlanarRegion
            New read-only region expanded within its design bounds.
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
        center = (
            np.mean(active, axis=0)
            if active.shape[0]
            else (self.bounds.lower + self.bounds.upper) / 2
        )
        scale = (
            np.where(self.bounds.lengths > np.finfo(float).eps, self.bounds.lengths, 1.0)
            if self.normalize_growth_direction
            else np.ones(self.bounds.dimension)
        )
        grown_all = tuple(
            PlanarCut(
                np.clip(
                    cut.anchor
                    + growth_rate
                    * self.bounds.lengths
                    * (
                        (
                            -cut.inward_normal
                            if self.growth_direction_type == "plane-direction"
                            else (cut.anchor - center) / scale
                        )
                        / max(
                            np.linalg.norm(
                                -cut.inward_normal
                                if self.growth_direction_type == "plane-direction"
                                else (cut.anchor - center) / scale
                            ),
                            np.finfo(float).eps,
                        )
                    ),
                    self.bounds.lower,
                    self.bounds.upper,
                ),
                cut.inward_normal,
                cut.normalization,
            )
            for cut in self.cuts
        )
        grown = tuple(
            cut
            for cut in grown_all
            if float(
                np.where(cut.direction >= 0, self.bounds.lower, self.bounds.upper) @ cut.direction
            )
            < cut.threshold
        )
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
        direction = (self.definition.samples - center) / scale
        norms = np.linalg.norm(direction, axis=1)
        unit = np.divide(
            direction,
            norms[:, None],
            out=np.zeros_like(direction),
            where=norms[:, None] > np.finfo(float).eps,
        )
        moved = np.clip(
            self.definition.samples + growth_rate * self.bounds.lengths * unit,
            self.bounds.lower,
            self.bounds.upper,
        )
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
            Nonnegative numerical tolerance. If ``None``, use a default based on the numeric scale.
        fixed_variables : object | None
            Optional variable values used to lift a lower-dimensional hull.
        maximum_candidates : int | None
            Limit on plane intersections examined; ``None`` disables the guard.

        Returns
        -------
        tuple[FloatArray, IntArray, float | None]
            Convex hull of retained evidence, or ``None`` when it is undefined.
        """

        if self.definition is None:
            return (
                np.empty((0, self.bounds.dimension), dtype=float),
                np.empty((0, self.bounds.dimension), dtype=int),
                None,
            )
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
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
        effective_bounds = self.sampling_box
        normals = [cut.direction for cut in self.cuts]
        thresholds = [cut.threshold for cut in self.cuts]
        normals.extend(np.eye(self.bounds.dimension))
        thresholds.extend(effective_bounds.lower)
        normals.extend(-np.eye(self.bounds.dimension))
        thresholds.extend(-effective_bounds.upper)
        matrix = np.asarray(normals, dtype=float)
        values = np.asarray(thresholds, dtype=float)
        if np.any(fixed_mask):
            values = values - matrix[:, fixed_mask] @ fixed[fixed_mask]
        reduced = matrix[:, free]
        if free.size == 0:
            feasible = np.all(values <= tolerance)
            points = np.empty((1 if feasible else 0, 0), dtype=float)
            return points, np.empty((0, 0), dtype=int), 1.0 if feasible else 0.0
        vertices: list[FloatArray] = []
        from itertools import combinations

        if maximum_candidates is not None:
            if (
                isinstance(maximum_candidates, bool)
                or not isinstance(maximum_candidates, int)
                or maximum_candidates < 1
            ):
                raise ValueError("maximum_candidates must be a positive integer or None")
            if comb(reduced.shape[0], free.size) > maximum_candidates:
                raise ValueError("convex hull exceeds maximum_candidates")
        for selected in combinations(range(reduced.shape[0]), free.size):
            equality = reduced[np.asarray(selected)]
            if np.linalg.matrix_rank(equality, tol=tolerance) < free.size:
                continue
            point = np.linalg.solve(equality, values[np.asarray(selected)])
            if np.all(reduced @ point >= values - tolerance):
                vertices.append(np.asarray(point, dtype=float))
        if not vertices:
            return (
                np.empty((0, free.size), dtype=float),
                np.empty((0, free.size), dtype=int),
                0.0,
            )
        points = np.unique(np.vstack(vertices), axis=0)
        if free.size == 1:
            points = np.sort(points, axis=0)
            index = np.arange(points.shape[0], dtype=int).reshape(-1, 1)
            return points, index, float(points[-1, 0] - points[0, 0])
        span = np.ptp(points, axis=0)
        scaled = (points - points[0]) / np.where(span > 0, span, 1.0)
        if points.shape[0] <= free.size or np.linalg.matrix_rank(scaled) < free.size:
            return points, np.empty((0, free.size), dtype=int), 0.0
        hull = ConvexHull(scaled)
        used = np.unique(hull.simplices)
        hull_points = points[used]
        remap = np.empty(points.shape[0], dtype=int)
        remap[used] = np.arange(used.size)
        return hull_points, remap[hull.simplices], float(hull.volume * np.prod(span))

    def get_convex_hull(
        self,
        tolerance: float = 1e-9,
        fixed_variables: object | None = None,
    ) -> tuple[FloatArray, IntArray, float | None]:
        """Compatibility spelling for :meth:`convex_hull`.

        Parameters
        ----------
        tolerance : float
            Nonnegative numerical tolerance. If ``None``, use a default based on the numeric scale.
        fixed_variables : object | None
            Optional variable values used to lift a lower-dimensional hull.

        Returns
        -------
        tuple[FloatArray, IntArray, float | None]
            Hull vertices, remapped simplex indices, and geometric measure;
            the measure is ``None`` when unavailable.
        """

        return self.convex_hull(tolerance, fixed_variables)
