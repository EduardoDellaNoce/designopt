# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Build, measure, and sample the regions of component solution space optimization (SSO).

Component SSO (see :mod:`designoptpy.sso`) represents the solution space as the Cartesian product
of one candidate region per component. A component layout
(:class:`~designoptpy.sso.regions.ComponentLayout`) maps the local coordinates of each component
to columns of the complete design. The design bounds limit the expansion of a region, and the
sampling box of a region limits its proposals.

Shape samples
-------------
A region definition keeps labeled boundary rows of its component, the shape rows. Trimming can
add them to the evaluated rows as acceptable rows, so that a new cut respects the boundary that
the region already has. Trimming works on complete designs, so each shape row needs values for
the other components: its complement coordinates. :class:`~designoptpy.sso.models.ShapeType`
selects how they are filled. These constructed rows describe geometry only; they receive no
model evaluation and certify no requirement.

Measures and common random numbers
----------------------------------
The measure of the product region is the product of the component measures. A component without
an exact measure uses a Monte Carlo estimate. Component ``i`` draws its estimate from the seed
``seed + i`` of the measure options, and it restarts from that seed for every estimate.

- One seed per estimate of a component is the technique of common random numbers. Growth and
  trimming compare two estimates of one component, and
  ``Var(X - Y) = Var(X) + Var(Y) - 2 Cov(X, Y)`` falls when the estimates are positively
  correlated. The comparisons then see less sampling noise.
- Distinct seeds of the components keep the product unbiased. For independent estimates,
  ``E[XY] = E[X] E[Y]``. One shared seed makes the components transform the same uniform
  numbers, and the covariance in ``E[XY] = E[X] E[Y] + Cov(X, Y)`` adds a bias. NumPy hashes an
  integer seed into the generator state, so neighboring seeds give unrelated sequences.

Limit: two runs whose seeds differ by less than the number of components share some component
seeds, for example component 1 of seed 0 and component 0 of seed 1.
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

    The counts describe observed work; they do not limit it. Iteration records report the
    change of these totals during each iteration.

    Attributes
    ----------
    proposals, batches : int, default=0
        Completed sampler proposals and batches in each sampler's reported units.
        Candidate samplers report component-region membership tests. Padding
        supplements report complete design rows. Simple shape completion reports
        generated local rows.
    """

    proposals: int = 0
    batches: int = 0

    def charge(self, proposals: int, batches: int) -> None:
        """Add completed sampler work.

        Parameters
        ----------
        proposals, batches : int
            Nonnegative proposal rows and completed batches.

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
    """Return a copy of the run measure options with the seed ``options.seed + component``.

    The module docstring explains the seeds (common random numbers). Every other field passes
    through unchanged.
    """
    return replace(options, seed=options.seed + component)


def _numeric_region_measure(
    region: CandidateRegion, measure_options: MeasureOptions, component: int
) -> float:
    """Return the numeric measure of one component region for growth and trimming.

    A region with ``estimate_measure`` (planar and corner regions) gives its Monte Carlo
    estimate (see :func:`_region_measure_estimate`). Another region gives its ``measure``
    property. A measure of ``None`` is replaced by the measure of the sampling box, so that
    growth and trimming can compare the region with measured regions. This serves custom and
    uninitialized regions. A fitted :class:`ConvexHullRegion` without a measure is the
    exception: its physical volume is outside the floating-point range, and the sampling box of
    its evidence is not its measure, so the measure is unavailable.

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
        ``region.estimate_measure(...)`` called with every field of the component options, or
        ``None`` for a region without ``estimate_measure``, such as a box or hull region, which
        computes its measure exactly.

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
    """Return the numeric measure of each component region (see :func:`_numeric_region_measure`).

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Component regions in layout order; the position of a region is its component index.
    measure_options : MeasureOptions
        Measure options of the run; component ``i`` uses the seed ``seed + i``.

    Returns
    -------
    FloatArray, shape (n_components,)
        Finite nonnegative measure of each region.

    Raises
    ------
    GeometryUnavailableError, ValueError
        As :func:`_numeric_region_measure`.
    """
    return np.asarray(
        [
            _numeric_region_measure(region, measure_options, component)
            for component, region in enumerate(regions)
        ],
        dtype=float,
    )


def _region_shape_points(region: CandidateRegion, sampling_box: Box) -> FloatArray:
    """Return the unique shape rows of a region definition inside a component box.

    Parameters
    ----------
    region : CandidateRegion
        Component region whose definition keeps inside and outside boundary rows.
    sampling_box : Box
        Current limits of the component coordinates.

    Returns
    -------
    FloatArray, shape (n_rows, region.bounds.dimension)
        Unique shape rows inside ``sampling_box``. Rows outside it stay in the definition but
        give no shape row. Empty without a definition.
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

    Component SSO calls every shape sampler as
    ``shape_sampler(regions, layout, sampling_box, shape_type, rng, *, controls=...)``.
    Built-in and custom shape samplers receive the same object and must honor it.

    Attributes
    ----------
    candidate_sampler : ComponentSamplingStrategy, default=sample_individual_feasible
        Candidate sampler that fills complement coordinates with designs inside the current
        regions. Component SSO passes its configured candidate sampler.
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
        """Check the control types without calling the sampler."""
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
    """Build complete-design shape rows from the boundary rows of the component regions.

    Shape rows are boundary rows of one component, completed with values of the other
    components (the complement coordinates). They describe geometry only: they receive no
    model evaluation and certify no requirement. ``shape_type`` selects the completion; see
    :class:`~designoptpy.sso.models.ShapeType` for the two choices and their tradeoff.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    layout : ComponentLayout
        Zero-based mapping from component to complete-design coordinates.
    sampling_box : Box
        Limits of the complete design. Boundary rows outside these limits give no shape row.
    shape_type : ShapeType
        ``SIMPLE`` gives, per inside and outside group, the largest component row count.
        ``ADVANCED`` gives the sum of the component row counts.
    rng : np.random.Generator
        Random generator of the completion. It advances.
    controls : ShapeSamplingControls, default=ShapeSamplingControls()
        ``ADVANCED`` fills the complement coordinates with ``controls.candidate_sampler`` and
        ``controls.candidate_controls``.

    Returns
    -------
    SamplingResult
        ``samples`` holds the shape rows, with shape ``(n_shape_samples, layout.dimension)``.
        ``padding_samples`` is empty. ``attempted_count`` and ``batches`` report the sampling
        work: ``ADVANCED`` reports the proposals and batches of the complement sampler in its
        units; ``SIMPLE`` counts each uniformly generated local row as one proposal and each
        filled component group as one batch.

    Raises
    ------
    SamplingLimitError
        If ``controls.candidate_controls.maximum_evaluations`` is smaller than
        ``n_rows * n_components`` for the complement rows of one component, or if the
        candidate sampler raises it. Each accepted complete design needs one membership test
        per component, so the check runs before the sampler call. The ``attempted_count`` and
        ``batches`` of the error include the work of the earlier components of this call, so
        that a caller can charge all completed work.
    TypeError
        If ``controls`` is not ``ShapeSamplingControls``.
    ValueError
        If the complement sampler returns invalid rows or rows outside ``sampling_box``.

    Notes
    -----
    With the built-in :func:`sample_individual_feasible` and no proposal cap, ``ADVANCED``
    draws all complement coordinates in one pooled call, with a distinct context row for every
    shape row. Independent contexts keep the constructed designs uncorrelated; a smaller shared
    pool could reduce the retained region. A component is sampled only when another component
    has shape rows. A custom sampler or a proposal cap gets one call per component instead,
    because a larger call can change the distribution of a correlated sampler or exceed a cap
    that permits each small call. The two paths consume different random draws, so for one
    seed they can give different trimmed regions. Near the rejection-batch limit of the
    sampler, one path can complete where the other raises ``SamplingLimitError``.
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
    """Return validated initial regions and the starting geometry kept for the result.

    A numeric start initializes the region of each component with ``initialize_from_box`` of
    its factory region (default :class:`PlanarRegion`), so that the region keeps its own
    membership rule and trimming policy. Supplied regions keep their geometry after the
    containment checks.

    Parameters
    ----------
    initial_design : Box, array-like, or sequence of CandidateRegion
        Complete-design point or bounds, or one region per component. A region sequence
        cannot also contain numeric entries.
    design_space : Box
        Outer bounds in complete-design variable order.
    layout : ComponentLayout
        Mapping from component-local to complete-design coordinates.
    options : ComponentSsoOptions
        Source of the common or per-component region factories.

    Returns
    -------
    regions : tuple of CandidateRegion
        Validated regions in component order.
    initial : Box or tuple of CandidateRegion
        The initial box, or the supplied regions.

    Raises
    ------
    ValueError
        If bounds, dimensions, component counts, or capabilities disagree.
    TypeError
        If a custom region lacks a geometry hook (see :func:`_require_trimming_capabilities`).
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
    """Require the geometry, construction, update, and trimming members of a component region.

    Parameters
    ----------
    region : CandidateRegion
        Candidate component region.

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
