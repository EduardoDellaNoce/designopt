"""Construct, expand, measure, and sample component regions for solution space optimization (SSO).

A component layout embeds local coordinates in complete designs. Region definitions supply boundary
sample rows.
Proposal boxes limit sampling while read-only design bounds limit expansion.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import cast

import numpy as np

from ._sample_contracts import _points
from .models import (
    Box,
    ComponentSamplingStrategy,
    ComponentSsoOptions,
    FloatArray,
    ShapeType,
    coerce_box,
)
from .regions import (
    CandidateRegion,
    ComponentLayout,
    PlanarRegion,
    SamplingResult,
    sample_individual_feasible,
)
from .regions.geometry import validate_geometry_comparable
from .regions.sampling import _validate_sampling_limits


@dataclass(slots=True)
class _SamplerCounts:
    """Accumulate the sampler work of one component optimization.

    Attributes
    ----------
    proposals, batches : int
        Completed sampler proposals and batches in each sampler's reported units.
        Independent component sampling reports local component rows. Padding
        supplements report complete design rows. Simple shape completion reports
        generated local rows.

    Notes
    -----
    Iteration records report the change of these totals during each iteration.
    The counts describe observed work. They do not limit it.
    """

    proposals: int = 0
    batches: int = 0

    def charge(self, proposals: int, batches: int) -> None:
        """Add completed sampler work after checking the reported counts.

        Parameters
        ----------
        proposals, batches : int
            Actual nonnegative proposal rows and completed batches.

        Raises
        ------
        ValueError
            If a count is not a nonnegative integer.
        """
        for name, value in (("proposals", proposals), ("batches", batches)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        self.proposals += proposals
        self.batches += batches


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
    counts: _SamplerCounts | None = None,
) -> FloatArray:
    """Assemble full-design points from component boundary definitions.
    Complement coordinates are the design variables outside the component whose boundary is being
    sampled.
    ADVANCED samples a full design inside the current component regions, then
    inserts one component's boundary coordinates. SIMPLE combines several
    components' boundary coordinates in shared rows and fills missing local
    coordinates uniformly from the proposal box.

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
        SIMPLE uses the largest component row count within each inside/outside
        shape group. ADVANCED uses the sum of per-component boundary row counts
        and samples complements inside the current regions.
        SIMPLE's uniformly completed coordinates need not lie inside their regions.
    rng : np.random.Generator
        Random generator used for sampling. Sampling advances its state.
    maximum_shape_samples : int | None, default=100000
        Maximum eligible constructed rows, checked before sampling. ``None`` removes
        the cap. The cap is checked before sampling complement coordinates.
    candidate_sampler : callable, optional
        Feasible full-design sampler used for advanced complement rows, with
        the same region/layout/count/generator inputs as component sampling.
    counts : _SamplerCounts or None
        Sampler-work totals of the calling component optimization. Advanced sampler
        proposals retain their reported units. Simple completion counts generated
        local rows.

    Returns
    -------
    FloatArray
        Full-design shape samples with shape ``(n_shape_samples, layout.dimension)``.

    Raises
    ------
    RuntimeError
        If a bound ``maximum_evaluations`` of the complement sampler cannot supply the rows.
    ValueError
        If shape rows exceed their cap or complementary sampling returns invalid rows.

    Notes
    -----
    These rows describe geometry and receive no new model evaluations.
    ADVANCED isolates one component's boundary evidence while keeping its
    complements inside their regions. SIMPLE can use fewer full-design rows
    and less sampling work by combining evidence. Their different completions
    can lead to different trimmed regions. Neither policy certifies performance
    requirements for these constructed rows.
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
                    if counts is not None:
                        counts.charge(count - available, 1)
            rows.append(result)
        return np.vstack(rows)
    complement_sampler = (
        sample_individual_feasible if candidate_sampler is None else candidate_sampler
    )
    native_sampler = inspect.unwrap(complement_sampler)
    while isinstance(native_sampler, partial):
        native_sampler = inspect.unwrap(native_sampler.func)
    owns_complement_limits = native_sampler is sample_individual_feasible
    complement_proposal_limit = None
    if owns_complement_limits:
        bound_sampler = inspect.unwrap(complement_sampler)
        while isinstance(bound_sampler, partial):
            bound_proposals = bound_sampler.keywords.get("maximum_evaluations")
            _validate_sampling_limits(
                0,
                bound_sampler.keywords.get("maximum_padding"),
                1,
                bound_proposals,
            )
            if bound_proposals is not None:
                complement_proposal_limit = (
                    bound_proposals
                    if complement_proposal_limit is None
                    else min(complement_proposal_limit, bound_proposals)
                )
            bound_sampler = inspect.unwrap(bound_sampler.func)
    advanced_rows: list[FloatArray] = []
    for points, indices in zip(definitions, layout.indices, strict=True):
        if points.shape[0] == 0:
            continue
        if (
            owns_complement_limits
            and complement_proposal_limit is not None
            and points.shape[0] * len(layout.indices) > complement_proposal_limit
        ):
            raise RuntimeError("shape complements exceed maximum_evaluations")
        sampled = (
            cast(Callable[..., SamplingResult], complement_sampler)(
                regions,
                layout,
                points.shape[0],
                rng,
                maximum_padding=0,
                maximum_evaluations=complement_proposal_limit,
            )
            if owns_complement_limits
            else complement_sampler(regions, layout, points.shape[0], rng)
        )
        if counts is not None:
            counts.charge(sampled.attempted_count, sampled.batches)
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
    """Return validated initial regions and the declared starting geometry.

    Parameters
    ----------
    initial_design : Box, array-like, or sequence of CandidateRegion
        Full-design point or bounds, or one supplied region per component.
        A region sequence cannot also contain numeric coordinate entries.
    design_space : Box
        Outer bounds in full-design variable order.
    layout : ComponentLayout
        Mapping from component-local to full-design coordinates.
    options : ComponentSsoOptions
        Optional common or per-component region factories.

    Returns
    -------
    regions, initial : tuple
        Validated regions in component order and the initial box or region
        tuple retained for the result.

    Raises
    ------
    ValueError
        If bounds, dimensions, component counts, or capabilities disagree.

    Notes
    -----
    Numeric starts initialize each factory's geometry through its own method.
    This preserves the region's membership rule and configured trimming policy.
    Supplied regions retain their existing geometry after containment checks.
    """

    entries = (
        tuple(initial_design)
        if isinstance(initial_design, Sequence)
        and not isinstance(initial_design, (str, bytes, Box, np.ndarray))
        else ()
    )
    region_flags = tuple(callable(getattr(entry, "classify", None)) for entry in entries)
    if any(region_flags):
        if not all(region_flags):
            raise ValueError("initial regions cannot be mixed with numeric coordinates")
        regions: tuple[CandidateRegion, ...] = entries
        initial: object = regions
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
        factories = options.candidate_factories
        if isinstance(factories, tuple) and len(factories) != len(layout.indices):
            raise ValueError("candidate_factories must have one factory per component")
        for component, index in enumerate(layout.indices):
            bounds = Box(design_space.lower[index], design_space.upper[index])
            initial_bounds = Box(initial_box.lower[index], initial_box.upper[index])
            factory = factories[component] if isinstance(factories, tuple) else factories
            configured = PlanarRegion(bounds) if factory is None else factory(bounds)
            _require_trimming_capabilities(configured)
            if not np.array_equal(configured.bounds.as_array(), bounds.as_array()):
                raise ValueError("candidate factory must preserve the local design bounds")
            region = configured.initialize_from_box(initial_bounds)
            regions_list.append(region)
        regions = tuple(regions_list)
        initial = initial_box
    if len(regions) != len(layout.indices):
        raise ValueError("initial regions and component count differ")
    for region, indices in zip(regions, layout.indices, strict=True):
        _require_trimming_capabilities(region)
        if region.bounds.dimension != indices.size:
            raise ValueError("candidate-region and component dimensions differ")
        if np.any(region.bounds.lower < design_space.lower[indices]) or np.any(
            region.bounds.upper > design_space.upper[indices]
        ):
            raise ValueError("initial regions must lie within the design space")
    return regions, initial


def _require_trimming_capabilities(region: CandidateRegion) -> None:
    """Require geometry, construction, update, and trimming methods needed by components."""
    validate_geometry_comparable(region)
    methods = ("classify", "expanded", "initialize_from_box", "propose_trimming", "apply_trimming")
    if not all(callable(getattr(region, name, None)) for name in methods):
        raise ValueError(
            "component candidate region must provide initialization, "
            "proposal, and apply capabilities"
        )
    if not all(
        hasattr(region, name) for name in ("bounds", "sampling_box", "measure", "definition")
    ):
        raise ValueError("component candidate region must provide bounded geometry and evidence")
