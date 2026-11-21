# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Construct, expand, measure, and sample component regions for solution space optimization (SSO).

A component layout embeds local coordinates in complete designs. Region definitions supply boundary
sample rows.
Proposal boxes limit sampling while read-only design bounds limit expansion.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import cast

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box

from ._sample_contracts import _points
from .geometry_policy import GeometryUnavailableError
from .models import ComponentSamplingStrategy, ComponentSsoOptions, ShapeType, coerce_box
from .regions import (
    CandidateRegion,
    ComponentLayout,
    ConvexHullRegion,
    MeasureEstimate,
    MeasureOptions,
    PlanarRegion,
    SamplingControls,
    SamplingLimitError,
    SamplingResult,
    sample_individual_feasible,
)
from .regions.geometry import validate_geometry_comparable


@dataclass(slots=True)
class _SamplerCounts:
    """Accumulate the sampler work of one component optimization or one shape-sampling call.

    Attributes
    ----------
    proposals, batches : int
        Completed sampler proposals and batches in each sampler's reported units.
        Candidate samplers report component-region membership tests. Padding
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

        Returns
        -------
        None
            No return value.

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
    """Assemble component sampling boxes into one full-design box.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Component regions in layout order.
    layout : ComponentLayout
        Full-design coordinates of each component; together they cover every coordinate once.

    Returns
    -------
    Box
        Full-design box whose coordinates of component ``i`` equal the sampling box of
        ``regions[i]``.
    """
    lower = np.empty(layout.dimension, dtype=float)
    upper = np.empty(layout.dimension, dtype=float)
    for region, indices in zip(regions, layout.indices, strict=True):
        # A box-region sampling box summarizes all retained evidence, so read it once.
        box = region.sampling_box
        lower[indices] = box.lower
        upper[indices] = box.upper
    return Box(lower, upper)


def _component_measure_options(options: MeasureOptions, component: int) -> MeasureOptions:
    """Return the measure options of one component: the run options with the seed ``seed + i``.

    Parameters
    ----------
    options : MeasureOptions
        Measure options of the run, with a nonnegative seed for component 0.
    component : int
        Zero-based component index in layout order, nonnegative.

    Returns
    -------
    MeasureOptions
        A copy whose seed is ``options.seed + component``. Every other field passes through
        unchanged, so a field added later keeps its value.

    Notes
    -----
    Each component estimates its measure from its own seed, so the components use different
    draws. Each component also restarts from its seed for every estimate, so all estimates of
    one component in a run use the same draws. This is the technique of common random numbers:
    the variance of the difference of two estimates, ``Var(X - Y) = Var(X) + Var(Y) - 2 Cov(X,
    Y)``, falls when the estimates are positively correlated, so the growth and trimming
    comparisons of one component see less sampling noise.

    The product region is a Cartesian product, so its measure is the product of the component
    measures. For independent component estimates ``X`` and ``Y``, ``E[XY] = E[X] E[Y]``, so
    unbiased component estimates give an unbiased product. One shared seed makes every
    component transform the same uniform numbers, so the estimates are correlated, and
    ``E[XY] = E[X] E[Y] + Cov(X, Y)`` adds a bias. A distinct seed per component removes that
    correlation. NumPy hashes the integer seed into the generator state, so neighboring seeds
    give unrelated sequences.

    Limit: two runs whose seeds differ by less than the number of components share some
    component seeds, for example component 1 of seed 0 and component 0 of seed 1. The seeds
    inside one run are distinct.
    """
    return replace(options, seed=options.seed + component)


def _numeric_region_measure(
    region: CandidateRegion, measure_options: MeasureOptions, component: int
) -> float:
    """Return a numeric optimization measure for generated or unconstrained regions.

    A region with ``estimate_measure`` (planar and corner regions) is measured with
    ``estimate_measure`` and the measure options of its component (see
    :func:`_component_measure_options`). Another region gives its ``measure`` property.

    A region without a measure (``None``) uses the measure of its sampling box, so growth and
    trimming can compare it with measured regions. Built-in regions initialized from a box
    already report that exact box measure; the substitution serves custom regions and
    uninitialized built-in regions. A fitted :class:`ConvexHullRegion` without a measure is
    different: its physical volume is outside the floating-point range, and its membership
    stays available. The sampling box of its evidence is not its measure, so the function
    reports the measure as unavailable instead.

    Parameters
    ----------
    region : CandidateRegion
        Component region.
    measure_options : MeasureOptions
        Measure options of the run (``ComponentSsoOptions.measure_options``).
    component : int
        Zero-based component index of ``region`` in layout order; it selects the seed.

    Returns
    -------
    float
        Finite nonnegative measure.

    Raises
    ------
    GeometryUnavailableError
        Status ``arithmetic-unavailable``: a fitted hull has no measure.
    ValueError
        If the measure is not a finite nonnegative real scalar.
    """

    estimate = _region_measure_estimate(region, measure_options, component)
    measure = region.measure if estimate is None else estimate.value
    if measure is None and isinstance(region, ConvexHullRegion) and region.equations is not None:
        raise GeometryUnavailableError(
            "the physical volume of a fitted hull is outside the floating-point range",
            status="arithmetic-unavailable",
        )
    raw = np.asarray(region.sampling_box.measure if measure is None else measure)
    if raw.ndim != 0 or np.iscomplexobj(raw) or not np.isfinite(raw):
        raise ValueError("candidate-region measure must be a finite nonnegative real scalar")
    value = float(raw)
    if value < 0:
        raise ValueError("candidate-region measure must be a finite nonnegative real scalar")
    return value


def _region_measure_estimate(
    region: CandidateRegion, measure_options: MeasureOptions, component: int
) -> MeasureEstimate | None:
    """Return the Monte Carlo estimate of one component region, or None without an estimator.

    Parameters
    ----------
    region : CandidateRegion
        Component region.
    measure_options : MeasureOptions
        Measure options of the run.
    component : int
        Zero-based component index of ``region`` in layout order; it selects the seed
        ``measure_options.seed + component``.

    Returns
    -------
    MeasureEstimate or None
        ``region.estimate_measure(...)`` with every field of the component options, including
        ``evaluation_batch_size``, or ``None`` for a region without ``estimate_measure``, such
        as a box or hull region, which computes its measure exactly.

    Raises
    ------
    TypeError
        If ``estimate_measure`` returns another type than :class:`MeasureEstimate`, or does
        not accept the ``evaluation_batch_size`` keyword.
    """
    estimator = getattr(region, "estimate_measure", None)
    if estimator is None:
        return None
    options = _component_measure_options(measure_options, component)
    estimate = estimator(
        options.number_samples,
        seed=options.seed,
        confidence_level=options.confidence_level,
        refresh=options.refresh,
        evaluation_batch_size=options.evaluation_batch_size,
    )
    if not isinstance(estimate, MeasureEstimate):
        raise TypeError("estimate_measure must return a MeasureEstimate")
    return estimate


def _component_measures(
    regions: Sequence[CandidateRegion], measure_options: MeasureOptions
) -> FloatArray:
    """Return numeric component measures, using sampling-box measure when unavailable.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Component regions in layout order; the position of a region is its component index.
    measure_options : MeasureOptions
        Measure options of the run; component ``i`` uses the seed ``seed + i``.

    Returns
    -------
    FloatArray, shape (n_components,)
        Finite nonnegative measure of each region; see :func:`_numeric_region_measure`.

    Raises
    ------
    GeometryUnavailableError
        A fitted hull has no measure (see :func:`_numeric_region_measure`).
    """
    return np.asarray(
        [
            _numeric_region_measure(region, measure_options, component)
            for component, region in enumerate(regions)
        ],
        dtype=float,
    )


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
        eligible = sampling_box.contains(definition.samples)
        shape = definition.samples[np.asarray(definition.is_shape, dtype=bool) & eligible]
        if shape.size:
            return np.unique(shape, axis=0)
    return np.empty((0, region.bounds.dimension), dtype=float)


@dataclass(frozen=True, slots=True)
class ShapeSamplingControls:
    """Complement sampler and its controls that component SSO passes to a shape sampler.

    Component solution space optimization (SSO) calls every shape sampler as
    ``shape_sampler(regions, layout, sampling_box, shape_type, rng, *, controls=...)``.
    The built-in and custom shape samplers receive the same object and must honor it.
    :func:`sample_component_shapes` accepts these values only through ``controls``.

    Attributes
    ----------
    candidate_sampler : ComponentSamplingStrategy, default=sample_individual_feasible
        Candidate sampler that completes rows with designs inside the current regions.
        Component SSO passes its configured candidate sampler.
    candidate_controls : SamplingControls, default=SamplingControls(maximum_padding=0)
        Controls passed unchanged to every ``candidate_sampler`` call. Component SSO passes
        its sampler proposal cap and no padding, because shape completion uses no padding rows.

    Raises
    ------
    TypeError
        If ``candidate_sampler`` is not callable or ``candidate_controls`` is not
        ``SamplingControls``.
    """

    candidate_sampler: ComponentSamplingStrategy = sample_individual_feasible
    candidate_controls: SamplingControls = field(
        default_factory=lambda: SamplingControls(maximum_padding=0)
    )

    def __post_init__(self) -> None:
        """Require each control to have its documented type.

        No call-time inputs.

        The method reads ``candidate_sampler`` and ``candidate_controls`` from this record.
        The sampler must be callable. The controls must be a SamplingControls record.
        Validation checks collaborator types without calling the sampler.

        Returns
        -------
        None
            No return value.
        """
        if not callable(self.candidate_sampler):
            raise TypeError("candidate_sampler must be callable")
        if not isinstance(self.candidate_controls, SamplingControls):
            raise TypeError("candidate_controls must be SamplingControls")


# Shared default of the built-in shape sampler. The record is frozen, so sharing it is safe.
_DEFAULT_SHAPE_CONTROLS = ShapeSamplingControls()


def sample_component_shapes(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    sampling_box: Box,
    shape_type: ShapeType,
    rng: np.random.Generator,
    *,
    controls: ShapeSamplingControls = _DEFAULT_SHAPE_CONTROLS,
) -> SamplingResult:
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
    controls : ShapeSamplingControls, default=ShapeSamplingControls()
        ADVANCED calls ``controls.candidate_sampler`` with ``controls.candidate_controls``
        for each component's complement rows. The uncapped built-in independent sampler
        draws one pool with a distinct context row for every shape row.

    Returns
    -------
    SamplingResult
        ``samples`` holds the full-design shape rows with shape
        ``(n_shape_samples, layout.dimension)``. ``padding_samples`` is empty.
        ``attempted_count`` and ``batches`` report the sampling work. ADVANCED reports
        the complement sampler's proposals and batches in their reported units.
        SIMPLE counts each uniformly generated local row as one proposal and each
        filled component group as one batch.

    Raises
    ------
    SamplingLimitError
        If ``controls.candidate_controls.maximum_evaluations`` is smaller than
        ``n_rows * n_components`` for one component's complement rows, or if the candidate
        sampler raises it. Every candidate sampler receives this pre-check, because each
        accepted complete design needs one membership test per component. The error's
        ``attempted_count`` and ``batches`` include the work of the earlier components of
        this call, so a caller can charge all completed work.
    TypeError
        If ``controls`` is not ``ShapeSamplingControls``.
    ValueError
        If complementary sampling returns invalid rows.

    Notes
    -----
    These rows describe geometry and receive no new model evaluations.
    ADVANCED isolates one component's boundary evidence while keeping its
    complements inside their regions. SIMPLE can use fewer full-design rows and less sampling
    work by combining evidence. Their different completions can lead to different trimmed
    regions. Neither policy certifies performance requirements for these constructed rows.

    Pooling keeps the distribution of every row and their independent contexts. It changes
    seeded draws and can change the trimmed region. Custom samplers and explicit proposal caps
    retain separate calls: a larger call can change a correlated sampler's distribution or
    exhaust a cap that permits each small call. Near the default rejection-batch limit, a seed
    can complete in one form and stop in the other. Components whose coordinates no context
    needs are not sampled by the pooled built-in path.
    """

    if not isinstance(controls, ShapeSamplingControls):
        raise TypeError("controls must be ShapeSamplingControls")
    empty = np.empty((0, layout.dimension), dtype=float)
    work = _SamplerCounts()
    component_boxes = tuple(
        Box(sampling_box.lower[indices], sampling_box.upper[indices]) for indices in layout.indices
    )
    if shape_type is ShapeType.SIMPLE:
        # SIMPLE fills the inside and the outside shape rows of all components in shared rows.
        groups = tuple(
            tuple(
                np.unique(
                    region.definition.samples[
                        np.asarray(region.definition.is_shape, dtype=bool)
                        & (region.definition.is_inside if inside else ~region.definition.is_inside)
                        & box.contains(region.definition.samples)
                    ],
                    axis=0,
                )
                if region.definition is not None
                else np.empty((0, region.bounds.dimension))
                for region, box in zip(regions, component_boxes, strict=True)
            )
            for inside in (True, False)
        )
        # The two groups of a region together hold all its shape rows inside the box.
        if not any(points.shape[0] for group in groups for points in group):
            return SamplingResult(empty, empty.copy(), 0, 0)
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
                    work.charge(count - available, 1)
            rows.append(result)
        return SamplingResult(np.vstack(rows), empty, work.proposals, work.batches)
    # ADVANCED completes the shape rows of each component separately.
    definitions = tuple(
        _region_shape_points(region, box)
        for region, box in zip(regions, component_boxes, strict=True)
    )
    if not any(points.shape[0] for points in definitions):
        return SamplingResult(empty, empty.copy(), 0, 0)
    proposal_limit = controls.candidate_controls.maximum_evaluations
    if controls.candidate_sampler is sample_individual_feasible and proposal_limit is None:
        # Give each shape row its own independent context. Sharing a smaller pool would
        # correlate the constructed designs and can reduce the retained region.
        counts = np.asarray([points.shape[0] for points in definitions])
        selected = tuple(
            int(index) for index in np.flatnonzero(np.count_nonzero(counts) - (counts > 0) > 0)
        )
        contexts = np.zeros((int(np.sum(counts)), layout.dimension), dtype=float)
        if selected:
            columns = np.concatenate([layout.indices[index] for index in selected])
            widths = [layout.indices[index].size for index in selected]
            offsets = np.cumsum([0, *widths])
            context_layout = ComponentLayout(
                tuple(
                    np.arange(offsets[index], offsets[index + 1]) for index in range(len(selected))
                ),
                int(offsets[-1]),
            )
            try:
                sampled = sample_individual_feasible(
                    tuple(regions[index] for index in selected),
                    context_layout,
                    contexts.shape[0],
                    rng,
                    controls=controls.candidate_controls,
                )
            except SamplingLimitError as error:
                raise SamplingLimitError(
                    str(error),
                    attempted_count=error.attempted_count,
                    batches=error.batches,
                    accepted_count=error.accepted_count,
                    requested_count=error.requested_count,
                    limit=error.limit,
                    component=(selected[error.component] if error.component is not None else None),
                ) from error
            contexts[:, columns] = sampled.samples
            work.charge(sampled.attempted_count, sampled.batches)
        offset = 0
        for points, indices in zip(definitions, layout.indices, strict=True):
            contexts[offset : offset + points.shape[0], indices] = points
            offset += points.shape[0]
        if np.any(contexts < sampling_box.lower) or np.any(contexts > sampling_box.upper):
            raise ValueError("candidate_sampler shape complements must lie inside sampling_box")
        return SamplingResult(contexts, empty.copy(), work.proposals, work.batches)
    advanced_rows: list[FloatArray] = []
    for points, indices in zip(definitions, layout.indices, strict=True):
        if points.shape[0] == 0:
            continue
        if proposal_limit is not None and points.shape[0] * len(layout.indices) > proposal_limit:
            raise SamplingLimitError(
                "shape complements exceed maximum_evaluations",
                attempted_count=work.proposals,
                batches=work.batches,
                accepted_count=0,
                requested_count=points.shape[0],
                limit="maximum_evaluations",
            )
        try:
            sampled = controls.candidate_sampler(
                regions,
                layout,
                points.shape[0],
                rng,
                controls=controls.candidate_controls,
            )
        except SamplingLimitError as error:
            # Report the work of this whole call, not only of the stopped sampler call.
            raise SamplingLimitError(
                str(error),
                attempted_count=work.proposals + error.attempted_count,
                batches=work.batches + error.batches,
                accepted_count=error.accepted_count,
                requested_count=error.requested_count,
                limit=error.limit,
                component=error.component,
            ) from error
        work.charge(sampled.attempted_count, sampled.batches)
        complements = _points(
            sampled.samples, layout.dimension, "candidate_sampler shape complements"
        ).copy()
        if complements.shape[0] != points.shape[0]:
            raise ValueError("candidate_sampler returned invalid shape complements")
        if np.any(complements < sampling_box.lower) or np.any(complements > sampling_box.upper):
            raise ValueError("candidate_sampler shape complements must lie inside sampling_box")
        complements[:, indices] = points
        advanced_rows.append(complements)
    return SamplingResult(
        np.vstack(advanced_rows) if advanced_rows else empty,
        empty.copy(),
        work.proposals,
        work.batches,
    )


def _initial_component_regions(
    initial_design: Box | ArrayLike | Sequence[CandidateRegion],
    design_space: Box,
    layout: ComponentLayout,
    options: ComponentSsoOptions,
) -> tuple[tuple[CandidateRegion, ...], Box | tuple[CandidateRegion, ...]]:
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
        Validated regions in component order and the initial box or region tuple retained for
        the result.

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
        initial: Box | tuple[CandidateRegion, ...] = regions
    else:
        # Entries without a classify method form numeric coordinates, not regions.
        initial_box = coerce_box(cast(Box | ArrayLike, initial_design))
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
    """Require geometry, construction, update, and trimming methods needed by components.

    Parameters
    ----------
    region : CandidateRegion
        Candidate component region.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    TypeError
        If a custom region lacks a geometry change or containment hook.
    ValueError
        If the region lacks a required method or attribute.
    """
    validate_geometry_comparable(region)
    methods = ("classify", "expanded", "initialize_from_box", "propose_trimming", "apply_trimming")
    if not all(callable(getattr(region, name, None)) for name in methods):
        raise ValueError(
            "component candidate region must provide initialization, "
            "proposal, and apply capabilities"
        )
    # The check reads the bounds, the sampling box, and the definition. The read of the
    # sampling box computes and keeps it, so later updates reuse its linear-program optima.
    # The measure is only looked up: a Monte Carlo measure is work that the caller may not need.
    missing = object()
    if (
        not all(hasattr(region, name) for name in ("bounds", "sampling_box", "definition"))
        or inspect.getattr_static(region, "measure", missing) is missing
    ):
        raise ValueError("component candidate region must provide bounded geometry and evidence")
