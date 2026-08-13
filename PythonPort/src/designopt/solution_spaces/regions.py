"""Candidate-region models and sampling algorithms.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product
from typing import Protocol, Self, runtime_checkable

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from .models import BoolArray, Box, FloatArray, IntArray


def _points(value: object, dimension: int, name: str = "samples") -> FloatArray:
    points = np.asarray(value, dtype=float)
    if points.ndim != 2 or points.shape[1] != dimension or np.any(~np.isfinite(points)):
        raise ValueError(f"{name} must be finite with shape (n_samples, {dimension})")
    return points


@dataclass(frozen=True, slots=True)
class RegionClassification:
    is_inside: BoolArray
    score: FloatArray


@runtime_checkable
class CandidateRegion(Protocol):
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
    bounds: Box
    vertices: FloatArray
    equations: FloatArray
    volume: float
    definition: RegionDefinition | None = None

    @classmethod
    def fit(cls, bounds: Box, samples: object, is_inside: object) -> ConvexHullRegion:
        points = _points(samples, bounds.dimension)
        labels = np.asarray(is_inside, dtype=bool)
        selected = points[labels]
        if selected.shape[0] <= bounds.dimension:
            raise ValueError("a full-dimensional convex hull needs at least dimension + 1 points")
        hull = ConvexHull(selected)
        return cls(
            bounds,
            selected[hull.vertices].copy(),
            np.asarray(hull.equations, dtype=float).copy(),
            float(hull.volume),
            RegionDefinition(points, labels),
        )

    @property
    def sampling_box(self) -> Box:
        return Box(np.min(self.vertices, axis=0), np.max(self.vertices, axis=0))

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
        scaled = self.vertices + growth_rate * self.bounds.lengths * np.sign(direction)
        scaled = np.clip(scaled, self.bounds.lower, self.bounds.upper)
        return ConvexHullRegion.fit(self.bounds, scaled, np.ones(scaled.shape[0], dtype=bool))


@dataclass(frozen=True, slots=True)
class PlanarCut:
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
    bounds: Box
    cuts: tuple[PlanarCut, ...] = ()
    definition: RegionDefinition | None = None
    tolerance: float = 1e-10
    measure_samples: int = 10_000
    sampling_bounds: Box | None = None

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
        points = rng.uniform(
            self.bounds.lower,
            self.bounds.upper,
            (self.measure_samples, self.bounds.dimension),
        )
        return float(np.prod(self.bounds.lengths) * np.mean(self.classify(points).is_inside))

    def classify(self, samples: object) -> RegionClassification:
        points = _points(samples, self.bounds.dimension)
        if not self.cuts:
            inside = self.bounds.classify(points)[0]
            return RegionClassification(inside, np.where(inside, -0.0, 1.0))
        distances = np.column_stack(
            [
                (cut.anchor @ (cut.inward_normal / cut.normalization))
                - points @ (cut.inward_normal / cut.normalization)
                - self.tolerance
                for cut in self.cuts
            ]
        )
        score = np.max(distances, axis=1)
        inside = (score <= 0) & self.bounds.classify(points)[0]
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
        if prune_redundant:
            combined = prune_planar_cuts(
                combined,
                self.bounds,
                parallel_tolerance=parallel_tolerance,
                redundancy_tolerance=redundancy_tolerance,
                detailed=detailed_redundancy,
            )
        return replace(self, cuts=combined, definition=definition or self.definition)

    def expanded(self, growth_rate: float) -> PlanarRegion:
        if growth_rate < 0:
            raise ValueError("growth_rate must be nonnegative")
        center = (self.bounds.lower + self.bounds.upper) / 2
        grown = tuple(
            PlanarCut(
                np.clip(
                    cut.anchor + growth_rate * (cut.anchor - center),
                    self.bounds.lower,
                    self.bounds.upper,
                ),
                cut.inward_normal,
                cut.normalization,
            )
            for cut in self.cuts
        )
        sampling_bounds = self.sampling_box.grown(self.bounds, growth_rate)
        return replace(self, cuts=grown, sampling_bounds=sampling_bounds)


@dataclass(frozen=True, slots=True)
class CornerCut:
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
    bounds: Box
    cuts: tuple[CornerCut, ...] = ()
    definition: RegionDefinition | None = None
    measure_samples: int = 10_000

    @property
    def sampling_box(self) -> Box:
        return self.bounds

    @property
    def active_design(self) -> FloatArray:
        if self.definition is None:
            return np.empty((0, self.bounds.dimension), dtype=float)
        return self.definition.samples[self.definition.is_inside]

    @property
    def measure(self) -> float:
        rng = np.random.default_rng(0)
        points = rng.uniform(
            self.bounds.lower,
            self.bounds.upper,
            (self.measure_samples, self.bounds.dimension),
        )
        return float(np.prod(self.bounds.lengths) * np.mean(self.classify(points).is_inside))

    def classify(self, samples: object) -> RegionClassification:
        points = _points(samples, self.bounds.dimension)
        if not self.cuts:
            inside = self.bounds.classify(points)[0]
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
        score = np.max(np.column_stack(removed_scores), axis=1)
        inside = ~removed & self.bounds.classify(points)[0]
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
        if prune_redundant:
            combined = prune_corner_cuts(combined, tolerance=redundancy_tolerance)
        return replace(self, cuts=combined, definition=definition or self.definition)

    def expanded(self, growth_rate: float) -> CornerRemovalRegion:
        if growth_rate < 0:
            raise ValueError("growth_rate must be nonnegative")
        anchors = tuple(
            CornerCut(
                np.clip(
                    cut.anchor
                    + growth_rate
                    * self.bounds.lengths
                    * np.where(cut.corner_direction, 1, -1),
                    self.bounds.lower,
                    self.bounds.upper,
                ),
                cut.corner_direction,
            )
            for cut in self.cuts
        )
        return replace(self, cuts=anchors)


@dataclass(frozen=True, slots=True)
class CombinedRegion:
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
    indices: tuple[IntArray, ...]
    dimension: int

    def __post_init__(self) -> None:
        converted = tuple(np.asarray(index, dtype=int).reshape(-1).copy() for index in self.indices)
        if not converted or any(index.size == 0 for index in converted):
            raise ValueError("each component must contain at least one index")
        joined = np.concatenate(converted)
        if np.any((joined < 0) | (joined >= self.dimension)):
            raise ValueError("component indices are outside the design dimension")
        if np.unique(joined).size != joined.size:
            raise ValueError("component indices must be disjoint and unique")
        if not np.array_equal(np.sort(joined), np.arange(self.dimension)):
            raise ValueError("components must form a complete zero-based partition")
        object.__setattr__(self, "indices", converted)

@dataclass(frozen=True, slots=True)
class SamplingResult:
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
    maximum_padding: int = 10_000,
    maximum_batches: int = 1_000,
    sample_design_space: bool = False,
) -> SamplingResult:
    """Rejection-sample complete designs feasible in every component region."""

    if len(regions) != len(layout.indices):
        raise ValueError("region and component counts differ")
    accepted: list[FloatArray] = []
    rejected: list[FloatArray] = []
    attempted = 0
    batches = 0
    need = number_samples
    while need > 0 and batches < maximum_batches and attempted < number_samples + maximum_padding:
        batch_size = min(max(need * 2, 1), number_samples + maximum_padding - attempted)
        bounds = [
            region.bounds if sample_design_space else region.sampling_box
            for region in regions
        ]
        points = np.empty((batch_size, layout.dimension), dtype=float)
        inside = np.ones(batch_size, dtype=bool)
        for region, indices, box in zip(regions, layout.indices, bounds, strict=True):
            component = rng.uniform(box.lower, box.upper, (batch_size, indices.size))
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
    return SamplingResult(samples, padding[:maximum_padding], attempted, batches)


def sample_individual_feasible(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    number_samples: int,
    rng: np.random.Generator,
    *,
    maximum_padding: int = 10_000,
    maximum_batches: int = 1_000,
) -> SamplingResult:
    """Sample every component independently, then assemble complete designs."""

    if len(regions) != len(layout.indices):
        raise ValueError("region and component counts differ")
    samples = np.empty((number_samples, layout.dimension), dtype=float)
    padding_rows: list[FloatArray] = []
    attempted_total = 0
    batches_total = 0
    for region, indices in zip(regions, layout.indices, strict=True):
        accepted: list[FloatArray] = []
        need = number_samples
        attempted = 0
        batches = 0
        while need and batches < maximum_batches and attempted < number_samples + maximum_padding:
            batch_size = min(max(need * 2, 1), number_samples + maximum_padding - attempted)
            box = region.sampling_box
            points = rng.uniform(box.lower, box.upper, (batch_size, indices.size))
            inside = region.classify(points).is_inside
            take = min(need, int(np.count_nonzero(inside)))
            if take:
                accepted.append(points[inside][:take])
            if np.any(~inside):
                expanded = np.full((np.count_nonzero(~inside), layout.dimension), np.nan)
                expanded[:, indices] = points[~inside]
                padding_rows.append(expanded)
            need -= take
            attempted += batch_size
            batches += 1
        if need:
            raise RuntimeError("candidate-region sampling limit reached before filling the sample")
        samples[:, indices] = np.vstack(accepted)
        attempted_total += attempted
        batches_total += batches
    padding = (
        np.vstack(padding_rows)
        if padding_rows
        else np.empty((0, layout.dimension), dtype=float)
    )
    return SamplingResult(samples, padding[:maximum_padding], attempted_total, batches_total)


def sample_set_hit_and_run(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    number_samples: int,
    rng: np.random.Generator,
    *,
    number_chains: int | None = None,
    steps_per_sample: int = 3,
    maximum_direction_attempts: int = 100,
) -> SamplingResult:
    """Sample component regions with bounded set hit-and-run walks.

    Each component uses independent chains. Known active designs seed chains;
    when no definition point is available, bounded rejection sampling locates a
    seed. Proposals are uniform along the current box chord and retained only
    when they lie in the candidate region.
    """

    if number_samples < 0:
        raise ValueError("number_samples must be nonnegative")
    if steps_per_sample <= 0 or maximum_direction_attempts <= 0:
        raise ValueError("walk limits must be positive")
    if len(regions) != len(layout.indices):
        raise ValueError("region and component counts differ")
    if number_samples == 0:
        empty = np.empty((0, layout.dimension), dtype=float)
        return SamplingResult(empty, empty.copy(), 0, 0)
    chain_count = min(
        number_samples,
        number_chains if number_chains is not None else max(1, 10 * layout.dimension),
    )
    samples = np.empty((number_samples, layout.dimension), dtype=float)
    attempted = 0
    batches = 0
    for region, indices in zip(regions, layout.indices, strict=True):
        box = region.sampling_box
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
        component_samples = np.empty((number_samples, indices.size), dtype=float)
        for sample_index in range(number_samples):
            chain_index = sample_index % chain_count
            current = chains[chain_index]
            for _ in range(steps_per_sample):
                moved = False
                for _ in range(maximum_direction_attempts):
                    direction = rng.normal(size=indices.size)
                    norm = np.linalg.norm(direction)
                    if norm <= np.finfo(float).eps:
                        continue
                    direction /= norm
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
            component_samples[sample_index] = current
            batches += 1
        samples[:, indices] = component_samples
    return SamplingResult(samples, np.empty((0, layout.dimension)), attempted, batches)


def all_corner_directions(dimension: int) -> tuple[BoolArray, ...]:
    return tuple(
        np.asarray(values, dtype=bool)
        for values in product((False, True), repeat=dimension)
    )
