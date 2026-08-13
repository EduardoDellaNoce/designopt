"""Candidate-region models and sampling algorithms.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from typing import Protocol, Self, runtime_checkable

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from designopt.core import deficit_to_label_score
from designopt.geometry.spatial import select_max_distance

from .models import BoolArray, Box, FloatArray, IntArray


def _points(value: object, dimension: int, name: str = "samples") -> FloatArray:
    points = np.asarray(value, dtype=float)
    if points.ndim != 2 or points.shape[1] != dimension or np.any(~np.isfinite(points)):
        raise ValueError(f"{name} must be finite with shape (n_samples, {dimension})")
    return points


@dataclass(frozen=True, slots=True)
class RegionClassification:
    """Inclusive region-membership mask and signed or ranked score."""

    is_inside: BoolArray
    score: FloatArray


@runtime_checkable
class CandidateRegion(Protocol):
    """Portable geometry protocol shared by all component candidate regions."""

    @property
    def bounds(self) -> Box: ...

    @property
    def sampling_box(self) -> Box: ...

    @property
    def measure(self) -> float: ...

    @property
    def active_design(self) -> FloatArray: ...

    def classify(self, samples: object) -> RegionClassification: ...

    def expanded(self, growth_rate: float) -> Self: ...


@dataclass(frozen=True, slots=True)
class RegionDefinition:
    """Samples and membership/shape labels retained as region evidence."""

    samples: FloatArray
    is_inside: BoolArray
    is_shape: BoolArray | None = None

    def __post_init__(self) -> None:
        samples = np.asarray(self.samples, dtype=float)
        inside = np.asarray(self.is_inside, dtype=bool)
        if samples.ndim != 2 or inside.shape != (samples.shape[0],):
            raise ValueError("definition samples and labels have incompatible shapes")
        shape = inside.copy() if self.is_shape is None else np.asarray(self.is_shape, dtype=bool)
        if shape.shape != inside.shape:
            raise ValueError("is_shape must have one value per sample")
        object.__setattr__(self, "samples", samples.copy())
        object.__setattr__(self, "is_inside", inside.copy())
        object.__setattr__(self, "is_shape", shape.copy())


@dataclass(frozen=True, slots=True)
class BoundingBoxRegion:
    """Axis-aligned candidate region bounded by a containing design space."""

    bounds: Box
    box: Box | None = None
    definition: RegionDefinition | None = None
    sampling_box_slack: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.sampling_box_slack <= 1:
            raise ValueError("sampling_box_slack must lie in [0, 1]")
        candidate = self.bounds if self.box is None else self.box
        if candidate.dimension != self.bounds.dimension:
            raise ValueError("box and bounds dimensions differ")
        object.__setattr__(self, "box", candidate)

    @property
    def sampling_box(self) -> Box:
        assert self.box is not None
        slack = self.sampling_box_slack
        return Box(
            self.box.lower * (1 - slack) + self.bounds.lower * slack,
            self.box.upper * (1 - slack) + self.bounds.upper * slack,
        )

    @property
    def measure(self) -> float:
        assert self.box is not None
        return float(np.prod(self.box.lengths))

    @property
    def active_design(self) -> FloatArray:
        if self.definition is None:
            return np.empty((0, self.bounds.dimension), dtype=float)
        return self.definition.samples[self.definition.is_inside]

    @classmethod
    def fit(
        cls,
        bounds: Box,
        samples: object,
        is_inside: object,
        *,
        sampling_box_slack: float = 0.0,
    ) -> BoundingBoxRegion:
        points = _points(samples, bounds.dimension)
        labels = np.asarray(is_inside, dtype=bool)
        if labels.shape != (points.shape[0],):
            raise ValueError("is_inside must have one entry per sample")
        selected = points[labels]
        box = (
            bounds
            if selected.size == 0
            else Box(np.min(selected, axis=0), np.max(selected, axis=0))
        )
        return cls(bounds, box, RegionDefinition(points, labels), sampling_box_slack)

    def classify(self, samples: object) -> RegionClassification:
        points = _points(samples, self.bounds.dimension)
        assert self.box is not None
        lower = self.box.lower - points
        upper = points - self.box.upper
        score = np.max(np.maximum(lower, upper), axis=1)
        return RegionClassification(score <= 0, score)

    def expanded(self, growth_rate: float) -> BoundingBoxRegion:
        from .box import grow_box

        assert self.box is not None
        return replace(self, box=grow_box(self.box, self.bounds, growth_rate))


@dataclass(frozen=True, slots=True)
class ConvexHullRegion:
    """Convex candidate region represented by vertices and facet equations."""

    bounds: Box
    vertices: FloatArray
    equations: FloatArray
    volume: float
    definition: RegionDefinition | None = None
    sampling_box_slack: float = 0.0
    normalize_variables: bool = False
    normalize_growth_direction: bool = False

    def __post_init__(self) -> None:
        vertices = _points(self.vertices, self.bounds.dimension, "vertices")
        equations = np.asarray(self.equations, dtype=float)
        if equations.ndim != 2 or equations.shape[1] != self.bounds.dimension + 1:
            raise ValueError("equations must have dimension + 1 columns")
        if not np.isfinite(equations).all() or not np.isfinite(self.volume) or self.volume < 0:
            raise ValueError("equations and volume must be finite and volume nonnegative")
        if not 0 <= self.sampling_box_slack <= 1:
            raise ValueError("sampling_box_slack must lie in [0, 1]")
        if not isinstance(self.normalize_variables, bool) or not isinstance(
            self.normalize_growth_direction, bool
        ):
            raise TypeError("normalization switches must be bool")
        object.__setattr__(self, "vertices", vertices.copy())
        object.__setattr__(self, "equations", equations.copy())

    @classmethod
    def fit(
        cls,
        bounds: Box,
        samples: object,
        is_inside: object,
        *,
        sampling_box_slack: float = 0.0,
        normalize_variables: bool = False,
        normalize_growth_direction: bool = False,
    ) -> ConvexHullRegion:
        points = _points(samples, bounds.dimension)
        labels = np.asarray(is_inside, dtype=bool)
        selected = points[labels]
        if selected.shape[0] <= bounds.dimension:
            raise ValueError("a full-dimensional convex hull needs at least dimension + 1 points")
        scale = np.where(bounds.lengths > np.finfo(float).eps, bounds.lengths, 1.0)
        hull_points = (selected - bounds.lower) / scale if normalize_variables else selected
        hull = ConvexHull(hull_points)
        equations = np.asarray(hull.equations, dtype=float).copy()
        if normalize_variables:
            normal = equations[:, :-1] / scale
            equations = np.column_stack(
                (normal, equations[:, -1] - normal @ bounds.lower)
            )
        physical_hull = ConvexHull(selected)
        return cls(
            bounds,
            selected[hull.vertices].copy(),
            equations,
            float(physical_hull.volume),
            RegionDefinition(points, labels),
            sampling_box_slack,
            normalize_variables,
            normalize_growth_direction,
        )

    @property
    def sampling_box(self) -> Box:
        active = Box(np.min(self.vertices, axis=0), np.max(self.vertices, axis=0))
        slack = self.sampling_box_slack
        return Box(
            active.lower * (1 - slack) + self.bounds.lower * slack,
            active.upper * (1 - slack) + self.bounds.upper * slack,
        )

    @property
    def measure(self) -> float:
        return self.volume

    @property
    def active_design(self) -> FloatArray:
        return self.vertices

    def classify(self, samples: object) -> RegionClassification:
        points = _points(samples, self.bounds.dimension)
        distances = points @ self.equations[:, :-1].T + self.equations[:, -1]
        score = np.max(distances, axis=1)
        return RegionClassification(score <= 10 * np.finfo(float).eps, score)

    def expanded(self, growth_rate: float) -> ConvexHullRegion:
        if growth_rate < 0:
            raise ValueError("growth_rate must be nonnegative")
        center = np.mean(self.vertices, axis=0)
        direction = self.vertices - center
        if self.normalize_growth_direction:
            direction = direction / np.where(
                self.bounds.lengths > np.finfo(float).eps,
                self.bounds.lengths,
                1.0,
            )
        norms = np.linalg.norm(direction, axis=1)
        unit = np.divide(
            direction,
            norms[:, None],
            out=np.zeros_like(direction),
            where=norms[:, None] > np.finfo(float).eps,
        )
        growth = self.bounds.lengths * unit
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = np.where(
                growth > 0,
                (self.bounds.upper - self.vertices) / growth,
                np.where(
                    growth < 0,
                    (self.bounds.lower - self.vertices) / growth,
                    np.inf,
                ),
            )
        steps = np.minimum(growth_rate, np.min(distance, axis=1))
        expanded = np.clip(
            self.vertices + steps[:, None] * growth,
            self.bounds.lower,
            self.bounds.upper,
        )
        expanded = np.unique(np.vstack((self.vertices, expanded)), axis=0)
        return ConvexHullRegion.fit(
            self.bounds,
            expanded,
            np.ones(expanded.shape[0], dtype=bool),
            sampling_box_slack=self.sampling_box_slack,
            normalize_variables=self.normalize_variables,
            normalize_growth_direction=self.normalize_growth_direction,
        )


@dataclass(frozen=True, slots=True)
class PlanarCut:
    """One normalized inward-facing half-space cut."""

    anchor: FloatArray
    inward_normal: FloatArray
    normalization: FloatArray

    def __post_init__(self) -> None:
        anchor = np.asarray(self.anchor, dtype=float)
        normal = np.asarray(self.inward_normal, dtype=float)
        normalization = np.asarray(self.normalization, dtype=float)
        if anchor.ndim != 1 or normal.shape != anchor.shape or normalization.shape != anchor.shape:
            raise ValueError("planar cut arrays must be equal one-dimensional vectors")
        safe = np.where(np.abs(normalization) > np.finfo(float).eps, normalization, 1.0)
        object.__setattr__(self, "anchor", anchor.copy())
        object.__setattr__(self, "inward_normal", normal.copy())
        object.__setattr__(self, "normalization", safe)

    @property
    def direction(self) -> FloatArray:
        """Return the scaled inward direction used by the half-space test."""

        return self.inward_normal / self.normalization

    @property
    def threshold(self) -> float:
        """Return the threshold in ``point @ direction >= threshold`` form."""

        return float(self.anchor @ self.direction)


def prune_planar_cuts(
    cuts: Sequence[PlanarCut],
    bounds: Box,
    *,
    parallel_tolerance: float = 1e-10,
    redundancy_tolerance: float = 1e-10,
    detailed: bool = True,
) -> tuple[PlanarCut, ...]:
    """Remove duplicate, dominated, and geometrically redundant half-spaces.

    Parallel half-spaces are reduced analytically. When ``detailed`` is true,
    a bounded linear program checks whether each remaining half-space can be
    violated while satisfying every other one.
    """

    if parallel_tolerance < 0 or redundancy_tolerance < 0:
        raise ValueError("redundancy tolerances must be nonnegative")
    selected: list[PlanarCut] = []
    normalized: list[tuple[FloatArray, float]] = []
    for cut in cuts:
        direction = cut.direction
        norm = float(np.linalg.norm(direction))
        if norm <= np.finfo(float).eps:
            continue
        unit = direction / norm
        threshold = cut.threshold / norm
        parallel_index = next(
            (
                index
                for index, (other_unit, _) in enumerate(normalized)
                if np.linalg.norm(unit - other_unit) <= parallel_tolerance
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
        other_indices = [other for other in range(len(selected)) if other != index]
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


@dataclass(frozen=True, slots=True)
class PlanarRegion:
    """Candidate region formed by a design box and a sequence of planar cuts."""

    bounds: Box
    cuts: tuple[PlanarCut, ...] = ()
    definition: RegionDefinition | None = None
    tolerance: float = 1e-10
    measure_samples: int = 10_000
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

    def __post_init__(self) -> None:
        if not np.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        for name in (
            "measure_samples",
            "check_redundancy_cadence",
            "measure_estimation_factor",
            "redundancy_batch_size",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(self.redundancy_digit_rounding_tolerance, bool)
            or not isinstance(self.redundancy_digit_rounding_tolerance, int)
            or self.redundancy_digit_rounding_tolerance < 0
        ):
            raise ValueError("redundancy_digit_rounding_tolerance must be nonnegative")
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
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")
        normalized_growth = self.growth_direction_type.casefold().replace("_", "-")
        if normalized_growth not in {"plane-direction", "away-from-center"}:
            raise ValueError(
                "growth_direction_type must be plane-direction or away-from-center"
            )
        object.__setattr__(self, "growth_direction_type", normalized_growth)
        if self.sampling_bounds is not None:
            if self.sampling_bounds.dimension != self.bounds.dimension:
                raise ValueError("sampling bounds and design bounds dimensions differ")
            if np.any(self.sampling_bounds.lower < self.bounds.lower) or np.any(
                self.sampling_bounds.upper > self.bounds.upper
            ):
                raise ValueError("sampling bounds must lie inside design bounds")
        if any(cut.anchor.size != self.bounds.dimension for cut in self.cuts):
            raise ValueError("planar cut dimensions differ from the region")

    @property
    def sampling_box(self) -> Box:
        return self.bounds if self.sampling_bounds is None else self.sampling_bounds

    @property
    def active_design(self) -> FloatArray:
        if self.definition is None:
            return np.empty((0, self.bounds.dimension), dtype=float)
        return self.definition.samples[self.definition.is_inside]

    @property
    def measure(self) -> float:
        # A deterministic local generator makes querying measure side-effect free.
        rng = np.random.default_rng(0)
        definition_count = 0 if self.definition is None else self.definition.samples.shape[0]
        number_samples = max(
            self.measure_samples,
            self.measure_estimation_factor * definition_count,
        )
        points = rng.uniform(
            self.bounds.lower,
            self.bounds.upper,
            (number_samples, self.bounds.dimension),
        )
        return float(np.prod(self.bounds.lengths) * np.mean(self.classify(points).is_inside))

    def classify(
        self,
        samples: object,
        include_bounding_box: bool = True,
        *,
        distance_to_plane_tolerance: float | None = None,
    ) -> RegionClassification:
        points = _points(samples, self.bounds.dimension)
        if not isinstance(include_bounding_box, bool):
            raise TypeError("include_bounding_box must be bool")
        tolerance = self.tolerance
        if distance_to_plane_tolerance is not None:
            tolerance = float(distance_to_plane_tolerance)
            if not np.isfinite(tolerance) or tolerance < 0:
                raise ValueError(
                    "distance_to_plane_tolerance must be finite and nonnegative"
                )
        if not self.cuts:
            inside = (
                self.bounds.classify(points)[0]
                if include_bounding_box
                else np.ones(points.shape[0], dtype=bool)
            )
            return RegionClassification(inside, np.where(inside, -0.0, 1.0))
        distances = np.column_stack(
            [
                (cut.anchor @ (cut.inward_normal / cut.normalization))
                - points @ (cut.inward_normal / cut.normalization)
                - tolerance
                for cut in self.cuts
            ]
        )
        if self.compute_variant_score:
            inside, score = deficit_to_label_score(distances)
        else:
            score = np.max(distances, axis=1)
            inside = score <= 0
        if include_bounding_box:
            bounds_inside, bounds_score = self.bounds.classify(points)
            inside &= bounds_inside
            score = np.maximum(score, bounds_score)
        return RegionClassification(inside, score)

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
        combined = self.cuts + tuple(cuts)
        should_prune = (
            prune_redundant
            and self.check_redundant_trimming_update
            and len(combined) % self.check_redundancy_cadence == 0
        )
        if should_prune:
            configured_tolerance = 10.0 ** (-self.redundancy_digit_rounding_tolerance)
            combined = prune_planar_cuts(
                combined,
                self.bounds,
                parallel_tolerance=max(parallel_tolerance, configured_tolerance),
                redundancy_tolerance=max(redundancy_tolerance, configured_tolerance),
                detailed=(
                    detailed_redundancy and self.perform_detailed_redundancy_check
                ),
            )
        return replace(self, cuts=combined, definition=definition or self.definition)

    def expanded(self, growth_rate: float) -> PlanarRegion:
        if growth_rate < 0:
            raise ValueError("growth_rate must be nonnegative")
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
        grown = tuple(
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
        if self.check_redundant_trimming_growth:
            configured_tolerance = 10.0 ** (-self.redundancy_digit_rounding_tolerance)
            grown = prune_planar_cuts(
                grown,
                self.bounds,
                parallel_tolerance=configured_tolerance,
                redundancy_tolerance=configured_tolerance,
                detailed=self.perform_detailed_redundancy_check,
            )
        sampling_bounds = self.sampling_box.grown(self.bounds, growth_rate)
        return replace(self, cuts=grown, sampling_bounds=sampling_bounds)


@dataclass(frozen=True, slots=True)
class CornerCut:
    """Axis-aligned corner-removal anchor and orientation."""

    anchor: FloatArray
    corner_direction: BoolArray

    def __post_init__(self) -> None:
        anchor = np.asarray(self.anchor, dtype=float)
        direction = np.asarray(self.corner_direction, dtype=bool)
        if anchor.ndim != 1 or direction.shape != anchor.shape:
            raise ValueError("corner cut arrays must be equal one-dimensional vectors")
        object.__setattr__(self, "anchor", anchor.copy())
        object.__setattr__(self, "corner_direction", direction.copy())

    @property
    def signed_anchor(self) -> FloatArray:
        """Return the threshold after orienting every corner toward positive infinity."""

        return np.where(self.corner_direction, self.anchor, -self.anchor)


def prune_corner_cuts(
    cuts: Sequence[CornerCut],
    *,
    tolerance: float = 1e-10,
) -> tuple[CornerCut, ...]:
    """Remove duplicate or dominated corner orthants while preserving order."""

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
        dominated = any(
            np.all(retained[index].signed_anchor <= threshold + tolerance)
            for index in matching
        )
        if dominated:
            continue
        retained = [
            other
            for index, other in enumerate(retained)
            if index not in matching
            or not np.all(threshold <= other.signed_anchor + tolerance)
        ]
        retained.append(cut)
    return tuple(retained)


@dataclass(frozen=True, slots=True)
class CornerRemovalRegion:
    """Candidate region formed by removing oriented corner boxes."""

    bounds: Box
    cuts: tuple[CornerCut, ...] = ()
    definition: RegionDefinition | None = None
    measure_samples: int = 10_000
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
    perform_detailed_redundancy_check: bool = True
    use_only_other_anchors_in_redundancy_check: bool = True
    measure_estimation_factor: int = 10
    use_3d_operations: bool = False
    compute_variant_score: bool = False

    def __post_init__(self) -> None:
        if not np.isfinite(self.detach_tolerance) or self.detach_tolerance < 0:
            raise ValueError("detach_tolerance must be finite and nonnegative")
        for name in (
            "measure_samples",
            "check_redundancy_cadence",
            "redundancy_batch_size",
            "measure_estimation_factor",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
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
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")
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
        if any(cut.anchor.size != self.bounds.dimension for cut in self.cuts):
            raise ValueError("corner cut dimensions differ from the region")

    @property
    def sampling_box(self) -> Box:
        return self.bounds if self.sampling_bounds is None else self.sampling_bounds

    @property
    def active_design(self) -> FloatArray:
        active = (
            np.empty((0, self.bounds.dimension), dtype=float)
            if self.definition is None
            else self.definition.samples[self.definition.is_inside]
        )
        if self.include_anchors_in_shape_definition and self.cuts:
            active = np.vstack((active, *(cut.anchor for cut in self.cuts)))
        return active

    @property
    def measure(self) -> float:
        rng = np.random.default_rng(0)
        definition_count = 0 if self.definition is None else self.definition.samples.shape[0]
        number_samples = max(
            self.measure_samples,
            self.measure_estimation_factor * definition_count,
        )
        points = rng.uniform(
            self.bounds.lower,
            self.bounds.upper,
            (number_samples, self.bounds.dimension),
        )
        return float(np.prod(self.bounds.lengths) * np.mean(self.classify(points).is_inside))

    def classify(
        self,
        samples: object,
        include_bounding_box: bool = True,
    ) -> RegionClassification:
        points = _points(samples, self.bounds.dimension)
        if not isinstance(include_bounding_box, bool):
            raise TypeError("include_bounding_box must be bool")
        if not self.cuts:
            inside = (
                self.bounds.classify(points)[0]
                if include_bounding_box
                else np.ones(points.shape[0], dtype=bool)
            )
            return RegionClassification(inside, np.where(inside, -0.0, 1.0))
        removed_scores: list[FloatArray] = []
        removed = np.zeros(points.shape[0], dtype=bool)
        for cut in self.cuts:
            directional = np.where(
                cut.corner_direction,
                points - cut.anchor,
                cut.anchor - points,
            )
            cut_removed = np.all(directional >= 0, axis=1)
            removed |= cut_removed
            removed_scores.append(np.min(directional, axis=1))
        deficits = np.column_stack(removed_scores)
        if self.compute_variant_score:
            inside, score = deficit_to_label_score(deficits)
        else:
            score = np.max(deficits, axis=1)
            inside = ~removed
        if include_bounding_box:
            bounds_inside, bounds_score = self.bounds.classify(points)
            inside &= bounds_inside
            score = np.maximum(score, bounds_score)
        return RegionClassification(inside, score)

    def updated(
        self,
        cuts: Sequence[CornerCut],
        definition: RegionDefinition | None = None,
        *,
        prune_redundant: bool = True,
        redundancy_tolerance: float = 1e-10,
    ) -> CornerRemovalRegion:
        combined = self.cuts + tuple(cuts)
        should_prune = (
            prune_redundant
            and self.check_redundant_trimming_update
            and len(combined) % self.check_redundancy_cadence == 0
        )
        if should_prune:
            combined = prune_corner_cuts(combined, tolerance=redundancy_tolerance)
        return replace(self, cuts=combined, definition=definition or self.definition)

    def expanded(self, growth_rate: float) -> CornerRemovalRegion:
        if growth_rate < 0:
            raise ValueError("growth_rate must be nonnegative")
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
            is_corner = np.all(
                (anchor <= self.bounds.lower + self.detach_tolerance)
                | (anchor >= self.bounds.upper - self.detach_tolerance)
            )
            if not is_corner:
                grown.append(CornerCut(anchor, cut.corner_direction))
        anchors = tuple(grown)
        if self.check_redundant_trimming_growth:
            anchors = prune_corner_cuts(anchors)
        sampling_bounds = self.sampling_box.grown(self.bounds, growth_rate)
        return replace(self, cuts=anchors, sampling_bounds=sampling_bounds)


@dataclass(frozen=True, slots=True)
class CombinedRegion:
    """Cartesian product of independently indexed component regions."""

    regions: tuple[CandidateRegion, ...]

    def __post_init__(self) -> None:
        if not self.regions:
            raise ValueError("regions must not be empty")

    @property
    def bounds(self) -> Box:
        return Box(
            np.concatenate([region.bounds.lower for region in self.regions]),
            np.concatenate([region.bounds.upper for region in self.regions]),
        )

    @property
    def sampling_box(self) -> Box:
        return Box(
            np.concatenate([region.sampling_box.lower for region in self.regions]),
            np.concatenate([region.sampling_box.upper for region in self.regions]),
        )

    @property
    def measure(self) -> float:
        return float(np.prod([region.measure for region in self.regions]))

    @property
    def active_design(self) -> FloatArray:
        return np.empty((0, self.bounds.dimension), dtype=float)

    def classify(self, samples: object) -> RegionClassification:
        points = _points(samples, self.bounds.dimension)
        offsets = np.cumsum([0, *(region.bounds.dimension for region in self.regions)])
        results = [
            region.classify(points[:, offsets[i] : offsets[i + 1]])
            for i, region in enumerate(self.regions)
        ]
        inside = np.logical_and.reduce([result.is_inside for result in results])
        score = np.max(np.column_stack([result.score for result in results]), axis=1)
        return RegionClassification(inside, score)

    def expanded(self, growth_rate: float) -> CombinedRegion:
        return CombinedRegion(tuple(region.expanded(growth_rate) for region in self.regions))


@dataclass(frozen=True, slots=True)
class ComponentLayout:
    """Validated disjoint zero-based indices for componentwise sampling."""

    indices: tuple[IntArray, ...]
    dimension: int
    require_complete: bool = True

    def __post_init__(self) -> None:
        converted = tuple(np.asarray(index, dtype=int).reshape(-1).copy() for index in self.indices)
        if not converted or any(index.size == 0 for index in converted):
            raise ValueError("each component must contain at least one index")
        joined = np.concatenate(converted)
        if np.any((joined < 0) | (joined >= self.dimension)):
            raise ValueError("component indices are outside the design dimension")
        if np.unique(joined).size != joined.size:
            raise ValueError("component indices must be disjoint and unique")
        if not isinstance(self.require_complete, bool):
            raise TypeError("require_complete must be bool")
        if self.require_complete and not np.array_equal(
            np.sort(joined),
            np.arange(self.dimension),
        ):
            raise ValueError("components must form a complete zero-based partition")
        object.__setattr__(self, "indices", converted)

@dataclass(frozen=True, slots=True)
class SamplingResult:
    """Generated feasible samples and padding-generation diagnostics."""

    samples: FloatArray
    padding_samples: FloatArray
    attempted_count: int
    batches: int


def sample_all_feasible(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    number_samples: int,
    rng: np.random.Generator,
    *,
    maximum_padding: int | None = None,
    maximum_batches: int = 1_000,
    maximum_evaluations: int | None = None,
    sample_design_space: bool = False,
    sampler: Callable[[Box, int, np.random.Generator], FloatArray] | None = None,
) -> SamplingResult:
    """Rejection-sample complete designs feasible in every component region."""

    if len(regions) != len(layout.indices):
        raise ValueError("region and component counts differ")
    if not layout.require_complete:
        raise ValueError("all-feasible sampling requires a complete component partition")
    if not isinstance(sample_design_space, bool):
        raise TypeError("sample_design_space must be bool")
    _validate_sampling_limits(number_samples, maximum_padding, maximum_batches, maximum_evaluations)
    base_sampler = _sample_uniform if sampler is None else sampler
    accepted: list[FloatArray] = []
    rejected: list[FloatArray] = []
    attempted = 0
    batches = 0
    need = number_samples
    while need > 0 and batches < maximum_batches:
        batch_size = number_samples
        if maximum_evaluations is not None and attempted + batch_size > maximum_evaluations:
            break
        bounds = [
            region.bounds if sample_design_space else region.sampling_box
            for region in regions
        ]
        points = np.empty((batch_size, layout.dimension), dtype=float)
        inside = np.ones(batch_size, dtype=bool)
        for region, indices, box in zip(regions, layout.indices, bounds, strict=True):
            component = np.asarray(base_sampler(box, batch_size, rng), dtype=float)
            if component.shape != (batch_size, indices.size) or np.any(~np.isfinite(component)):
                raise ValueError("sampler returned invalid component samples")
            points[:, indices] = component
            inside &= region.classify(component).is_inside
        take = min(need, int(np.count_nonzero(inside)))
        if take:
            accepted.append(points[inside][:take])
        if np.any(~inside):
            rejected.append(points[~inside])
        need -= take
        attempted += batch_size
        batches += 1
    samples = np.vstack(accepted) if accepted else np.empty((0, layout.dimension), dtype=float)
    padding = np.vstack(rejected) if rejected else np.empty((0, layout.dimension), dtype=float)
    if need:
        raise RuntimeError("candidate-region sampling limit reached before filling the sample")
    returned_padding = padding if maximum_padding is None else padding[:maximum_padding]
    return SamplingResult(samples, returned_padding, attempted, batches)


def sample_individual_feasible(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    number_samples: int,
    rng: np.random.Generator,
    *,
    maximum_padding: int | None = None,
    maximum_batches: int = 1_000,
    maximum_evaluations: int | None = None,
    sample_design_space: bool = False,
    sampler: Callable[[Box, int, np.random.Generator], FloatArray] | None = None,
    require_complete_component_partition: bool = True,
) -> SamplingResult:
    """Sample every component independently, then assemble complete designs."""

    if len(regions) != len(layout.indices):
        raise ValueError("region and component counts differ")
    if not isinstance(require_complete_component_partition, bool):
        raise TypeError("require_complete_component_partition must be bool")
    covered = np.unique(np.concatenate(layout.indices))
    complete = np.array_equal(covered, np.arange(layout.dimension))
    if require_complete_component_partition and not complete:
        raise ValueError("components must form a complete zero-based partition")
    if not isinstance(sample_design_space, bool):
        raise TypeError("sample_design_space must be bool")
    _validate_sampling_limits(number_samples, maximum_padding, maximum_batches, maximum_evaluations)
    if number_samples == 0:
        empty = np.empty((0, layout.dimension), dtype=float)
        return SamplingResult(empty, empty.copy(), 0, 0)
    base_sampler = _sample_uniform if sampler is None else sampler
    samples = np.full((number_samples, layout.dimension), np.nan, dtype=float)
    padding_components: list[FloatArray] = []
    attempted_total = 0
    batches_total = 0
    for region, indices in zip(regions, layout.indices, strict=True):
        accepted: list[FloatArray] = []
        need = number_samples
        attempted = 0
        batches = 0
        rejected: list[FloatArray] = []
        while need and batches < maximum_batches:
            batch_size = number_samples
            if maximum_evaluations is not None and attempted + batch_size > maximum_evaluations:
                break
            box = region.bounds if sample_design_space else region.sampling_box
            points = np.asarray(base_sampler(box, batch_size, rng), dtype=float)
            if points.shape != (batch_size, indices.size) or np.any(~np.isfinite(points)):
                raise ValueError("sampler returned invalid component samples")
            inside = region.classify(points).is_inside
            take = min(need, int(np.count_nonzero(inside)))
            if take:
                accepted.append(points[inside][:take])
            if np.any(~inside):
                rejected.append(points[~inside])
            need -= take
            attempted += batch_size
            batches += 1
        if need:
            raise RuntimeError("candidate-region sampling limit reached before filling the sample")
        samples[:, indices] = np.vstack(accepted)
        component_padding = (
            np.vstack(rejected)
            if rejected
            else np.empty((0, indices.size), dtype=float)
        )
        if maximum_padding is not None:
            component_padding = component_padding[:maximum_padding]
        padding_components.append(component_padding)
        attempted_total += attempted
        batches_total += batches
    padding_count = max((item.shape[0] for item in padding_components), default=0)
    if maximum_padding is not None:
        padding_count = min(padding_count, maximum_padding)
    padding = np.full((padding_count, layout.dimension), np.nan, dtype=float)
    for component_padding, region, indices in zip(
        padding_components, regions, layout.indices, strict=True
    ):
        retained = min(component_padding.shape[0], padding_count)
        if retained:
            padding[:retained, indices] = component_padding[:retained]
        if retained < padding_count:
            box = region.bounds if sample_design_space else region.sampling_box
            padding[retained:, indices] = base_sampler(
                box,
                padding_count - retained,
                rng,
            )
    return SamplingResult(samples, padding, attempted_total, batches_total)


def _sample_uniform(box: Box, number_samples: int, rng: np.random.Generator) -> FloatArray:
    return rng.uniform(box.lower, box.upper, (number_samples, box.dimension))


def _validate_sampling_limits(
    number_samples: int,
    maximum_padding: int | None,
    maximum_batches: int,
    maximum_evaluations: int | None,
) -> None:
    for value, name, minimum in (
        (number_samples, "number_samples", 0),
        (maximum_batches, "maximum_batches", 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer not less than {minimum}")
    if maximum_padding is not None and (
        isinstance(maximum_padding, bool)
        or not isinstance(maximum_padding, int)
        or maximum_padding < 0
    ):
        raise ValueError("maximum_padding must be a nonnegative integer or None")
    if maximum_evaluations is not None and (
        isinstance(maximum_evaluations, bool)
        or not isinstance(maximum_evaluations, int)
        or maximum_evaluations <= 0
    ):
        raise ValueError("maximum_evaluations must be a positive integer or None")


def sample_set_hit_and_run(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    number_samples: int,
    rng: np.random.Generator,
    *,
    number_chains: int | None = None,
    number_candidate_samples: int | None = None,
    steps_per_sample: int = 3,
    maximum_direction_attempts: int = 100,
    boundary_refinement_steps: int = 8,
    sample_design_space: bool = False,
    direction_sampler: Callable[[Box, int, np.random.Generator], FloatArray] | None = None,
    sampler: Callable[[Box, int, np.random.Generator], FloatArray] | None = None,
    boundary_locator: Callable[
        [CandidateRegion, FloatArray, FloatArray, Box, int], tuple[float, float]
    ]
    | None = None,
    selection: str = "max_distance",
    selection_strategy: Callable[
        [FloatArray, FloatArray, int, np.random.Generator], IntArray
    ]
    | None = None,
    region_limit_line_search_options: int | Sequence[object] | Mapping[str, object] | None = None,
    selection_distance_options: Sequence[object] | Mapping[str, object] | None = None,
) -> SamplingResult:
    """Sample component regions with bounded set hit-and-run walks.

    Each component uses independent chains. Known active designs seed chains;
    when no definition point is available, bounded rejection sampling locates a
    seed. Proposals are uniform along the current box chord and retained only
    when they lie in the candidate region.
    """

    if (
        isinstance(number_samples, bool)
        or not isinstance(number_samples, int)
        or number_samples < 0
    ):
        raise ValueError("number_samples must be a nonnegative integer")
    if region_limit_line_search_options is not None:
        if isinstance(region_limit_line_search_options, Mapping):
            normalized_options = {
                str(name).casefold().replace("_", "").replace("-", ""): value
                for name, value in region_limit_line_search_options.items()
            }
            value = normalized_options.get(
                "maxiterations",
                normalized_options.get("maximumiterations", boundary_refinement_steps),
            )
        elif isinstance(region_limit_line_search_options, Sequence) and not isinstance(
            region_limit_line_search_options,
            (str, bytes),
        ):
            line_options = tuple(region_limit_line_search_options)
            if len(line_options) != 1:
                raise ValueError(
                    "region_limit_line_search_options must contain one iteration count"
                )
            value = line_options[0]
        else:
            value = region_limit_line_search_options
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError("boundary-refinement iterations must be a positive integer")
        boundary_refinement_steps = int(value)
    if (
        isinstance(steps_per_sample, bool)
        or not isinstance(steps_per_sample, int)
        or steps_per_sample <= 0
        or isinstance(maximum_direction_attempts, bool)
        or not isinstance(maximum_direction_attempts, int)
        or maximum_direction_attempts <= 0
        or isinstance(boundary_refinement_steps, bool)
        or not isinstance(boundary_refinement_steps, int)
        or boundary_refinement_steps <= 0
    ):
        raise ValueError("walk limits must be positive")
    if len(regions) != len(layout.indices):
        raise ValueError("region and component counts differ")
    if not layout.require_complete:
        raise ValueError("hit-and-run sampling requires a complete component partition")
    if not isinstance(sample_design_space, bool):
        raise TypeError("sample_design_space must be bool")
    if number_samples == 0:
        empty = np.empty((0, layout.dimension), dtype=float)
        return SamplingResult(empty, empty.copy(), 0, 0)
    requested_candidates = (
        number_candidate_samples
        if number_candidate_samples is not None
        else number_chains
    )
    chain_count = (
        10 * number_samples if requested_candidates is None else requested_candidates
    )
    if (
        isinstance(chain_count, bool)
        or not isinstance(chain_count, int)
        or chain_count < number_samples
    ):
        raise ValueError("number_candidate_samples must be an integer at least number_samples")
    if not isinstance(selection, str):
        raise TypeError("selection must be str")
    criterion = selection.casefold().replace("-", "_")
    if criterion not in ("max_distance", "random"):
        raise ValueError("selection must be 'max_distance' or 'random'")
    if sampler is not None and direction_sampler is not None:
        raise ValueError("provide sampler or direction_sampler, not both")
    sample_direction = direction_sampler or sampler or _sample_uniform
    locate_boundary = _region_chord if boundary_locator is None else boundary_locator
    normalize_selection, selection_metric, distance_options = _selection_distance_config(
        selection_distance_options
    )
    samples = np.empty((number_samples, layout.dimension), dtype=float)
    attempted = 0
    batches = 0
    for region, indices in zip(regions, layout.indices, strict=True):
        box = region.bounds if sample_design_space else region.sampling_box
        active = np.asarray(region.active_design, dtype=float)
        seeds = (
            active[region.classify(active).is_inside]
            if active.size
            else np.empty((0, indices.size))
        )
        if seeds.shape[0] == 0:
            for _ in range(maximum_direction_attempts):
                candidates = rng.uniform(
                    box.lower,
                    box.upper,
                    (max(chain_count * 2, 16), indices.size),
                )
                attempted += candidates.shape[0]
                inside = candidates[region.classify(candidates).is_inside]
                if inside.shape[0]:
                    seeds = inside
                    break
            if seeds.shape[0] == 0:
                raise RuntimeError("could not find a feasible hit-and-run seed")
        seed_indices = rng.integers(0, seeds.shape[0], chain_count)
        chains = seeds[seed_indices].copy()
        for chain_index in range(chain_count):
            current = chains[chain_index]
            for _ in range(steps_per_sample):
                moved = False
                for _ in range(maximum_direction_attempts):
                    direction_sample = np.asarray(
                        sample_direction(
                            Box(-np.ones(indices.size), np.ones(indices.size)),
                            1,
                            rng,
                        ),
                        dtype=float,
                    )
                    if direction_sample.shape != (1, indices.size) or np.any(
                        ~np.isfinite(direction_sample)
                    ):
                        raise ValueError("direction_sampler returned invalid directions")
                    direction = direction_sample[0]
                    norm = np.linalg.norm(direction)
                    if norm <= np.finfo(float).eps:
                        continue
                    direction /= norm
                    chord_lower, chord_upper = locate_boundary(
                        region,
                        current,
                        direction,
                        box,
                        boundary_refinement_steps,
                    )
                    if (
                        not np.isfinite(chord_lower)
                        or not np.isfinite(chord_upper)
                        or chord_lower > chord_upper
                    ):
                        continue
                    proposal = current + rng.uniform(chord_lower, chord_upper) * direction
                    attempted += 1
                    if region.classify(proposal[None, :]).is_inside[0]:
                        current = proposal
                        moved = True
                        break
                if not moved:
                    break
            chains[chain_index] = current
            batches += 1
        if selection_strategy is not None:
            selected = np.asarray(
                selection_strategy(seeds, chains, number_samples, rng),
                dtype=int,
            ).reshape(-1)
        elif criterion == "random":
            selected = rng.choice(chain_count, number_samples, replace=False)
        else:
            selected = select_max_distance(
                seeds,
                chains,
                number_samples,
                normalize_dimensions=normalize_selection,
                metric=selection_metric,
                distance_options=distance_options,
            )
        if selected.shape != (number_samples,) or np.any(
            (selected < 0) | (selected >= chain_count)
        ) or np.unique(selected).size != selected.size:
            raise ValueError("selection_strategy returned invalid candidate indices")
        samples[:, indices] = chains[selected]
    return SamplingResult(samples, np.empty((0, layout.dimension)), attempted, batches)


def _region_chord(
    region: CandidateRegion,
    current: FloatArray,
    direction: FloatArray,
    box: Box,
    refinement_steps: int,
) -> tuple[float, float]:
    with np.errstate(divide="ignore", invalid="ignore"):
        lower_t = np.where(
            direction > 0,
            (box.lower - current) / direction,
            (box.upper - current) / direction,
        )
        upper_t = np.where(
            direction > 0,
            (box.upper - current) / direction,
            (box.lower - current) / direction,
        )
    chord_lower = float(np.max(lower_t))
    chord_upper = float(np.min(upper_t))

    def inside_limit(limit: float) -> float:
        endpoint = current + limit * direction
        if region.classify(endpoint[None, :]).is_inside[0]:
            return limit
        inside_t = 0.0
        outside_t = limit
        for _ in range(refinement_steps):
            midpoint = (inside_t + outside_t) / 2
            point = current + midpoint * direction
            if region.classify(point[None, :]).is_inside[0]:
                inside_t = midpoint
            else:
                outside_t = midpoint
        return inside_t

    return inside_limit(chord_lower), inside_limit(chord_upper)


def _selection_distance_config(
    options: Sequence[object] | Mapping[str, object] | None,
) -> tuple[bool, str, Mapping[str, object] | None]:
    """Parse selection-distance options into SciPy distance controls."""

    if options is None:
        return True, "euclidean", None
    if isinstance(options, Mapping):
        supplied = dict(options)
    elif isinstance(options, Sequence) and not isinstance(options, (str, bytes)):
        values = tuple(options)
        if len(values) % 2 or not all(isinstance(name, str) for name in values[::2]):
            raise ValueError("selection_distance_options must contain name-value pairs")
        supplied = {
            str(name): value
            for name, value in zip(values[::2], values[1::2], strict=True)
        }
    else:
        raise TypeError("selection_distance_options must be a mapping or name-value sequence")
    normalized = {
        str(name).casefold().replace("_", "").replace("-", ""): value
        for name, value in supplied.items()
    }
    normalize = normalized.pop("normalizedimensions", True)
    if not isinstance(normalize, bool):
        raise TypeError("NormalizeDimensions must be bool")
    metric = normalized.pop("distance", normalized.pop("metric", "euclidean"))
    if not isinstance(metric, str):
        raise TypeError("distance metric must be text")
    return normalize, metric, normalized or None


def all_corner_directions(dimension: int) -> tuple[BoolArray, ...]:
    """Return all Boolean corner orientations for a nonnegative dimension."""

    return tuple(
        np.asarray(values, dtype=bool)
        for values in product((False, True), repeat=dimension)
    )
