"""Generate feasible designs from component candidate regions.

Uniform rejection sampling retains inside proposals and can preserve rejected rows as padding.
Individual sampling assembles accepted local rows into complete designs. Hit-and-run sampling
proposes points along approximate retained chords inside proposal boxes.
All methods enforce configured work limits before additional sampling.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, IntArray, as_float_array
from designopt.core.geometry import Box, region_limit_line_search
from designopt.core.regions import select_max_distance
from designopt.core.resources import ResourceBudgetPolicy

from .base import CandidateRegion, SamplingMethod, _strict_logical
from .layout import ComponentLayout

_MAXIMUM_UNBOUNDED_PADDING_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class SamplingWorkPlan:
    """Sampling row-work and retained owned-output allocation estimates.

    Attributes
    ----------
    requested_rows, dimension, components : int
        Requested complete rows, full variables and region count.
    maximum_generated_rows : int
        Configured upper bound on proposals across the execution.
    retained_bytes : int
        Estimated complete sample and padding output bytes. Configured function allocations
        and caller-owned region evidence are excluded.
    maximum_classification_cells : int
        Upper estimate of generated-row membership checks. Default hit-and-run
        includes chord refinement; caller-supplied locator internals are excluded.
    peak_work_bytes : int
        Conservative owned retained-output, batch, copy and chain array estimate.
    """

    requested_rows: int
    dimension: int
    components: int
    maximum_generated_rows: int
    retained_bytes: int
    maximum_classification_cells: int = 0
    peak_work_bytes: int = 0

    def __post_init__(self) -> None:
        """Require nonnegative integer row, component and allocation estimates."""
        for name in (
            "requested_rows",
            "dimension",
            "components",
            "maximum_generated_rows",
            "retained_bytes",
            "maximum_classification_cells",
            "peak_work_bytes",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")


def _sampling_plan(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    number_samples: int,
    maximum_generated_rows: int,
    maximum_padding: int | None,
    resource_policy: ResourceBudgetPolicy | None,
    *,
    maximum_batch_rows: int | None = None,
    maximum_classification_checks: int = 1,
    additional_owned_bytes: int = 0,
) -> SamplingWorkPlan:
    """Validate component widths and admit estimated owned sampling arrays.

    Parameters
    ----------
    regions : sequence of CandidateRegion
        Regions in component-layout order.
    layout : ComponentLayout
        Mapping from local coordinates to full-design columns.
    number_samples : int
        Nonnegative requested output row count.
    maximum_generated_rows : int
        Resolved proposal-row allowance across the operation.
    maximum_padding : int or None
        Retained padding cap. ``None`` estimates retention of all allowed proposals.
    resource_policy : ResourceBudgetPolicy or None
        Optional limits on variables, requested rows, and owned array bytes.
    maximum_batch_rows : int or None
        Largest proposal batch. ``None`` uses the requested output count.
    maximum_classification_checks : int
        Estimated membership checks per proposal and component.
    additional_owned_bytes : int
        Extra chain or method-specific retained allocation estimate.

    Returns
    -------
    SamplingWorkPlan
        Proposal, membership-cell, retained-output, and peak-array estimates.

    Notes
    -----
    Output copies and transient batches can coexist, so peak bytes exceed output bytes.
    Caller-owned region evidence and custom-function allocations are outside this estimate.
    Runtime proposal accounting separately enforces the actual generated-row allowance.
    """
    if len(regions) != len(layout.indices):
        raise ValueError("region and component counts differ")
    for region, indices in zip(regions, layout.indices, strict=True):
        if region.bounds.dimension != indices.size or region.sampling_box.dimension != indices.size:
            raise ValueError("region dimension must match component layout")
    padding = maximum_generated_rows if maximum_padding is None else maximum_padding
    retained = (number_samples + padding) * layout.dimension * 8
    batch_rows = number_samples if maximum_batch_rows is None else maximum_batch_rows
    cells = maximum_generated_rows * len(regions) * maximum_classification_checks
    peak = (
        retained * 2
        + batch_rows * (layout.dimension * 24 + (len(regions) + 1) * 8)
        + additional_owned_bytes
    )
    plan = SamplingWorkPlan(
        number_samples,
        layout.dimension,
        len(regions),
        maximum_generated_rows,
        retained,
        cells,
        peak,
    )
    if resource_policy is not None:
        if not isinstance(resource_policy, ResourceBudgetPolicy):
            raise TypeError("resource_policy must be ResourceBudgetPolicy or None")
        resource_policy.require_at_most(layout.dimension, "maximum_variables", "region sampling")
        resource_policy.require_at_most(number_samples, "maximum_samples", "region sampling")
        resource_policy.require_at_most(
            peak, "maximum_memory_estimate_bytes", "region sampling arrays"
        )
    return plan


def _check_sampling_cancelled(cancellation: Callable[[], bool] | None) -> None:
    """Stop cooperatively before an owned proposal batch or direction step."""
    if cancellation is not None and cancellation():
        raise RuntimeError("region sampling cancelled")


@dataclass(frozen=True, slots=True, eq=False)
class SamplingResult(ImmutableArrayRecord):
    """Generated feasible samples and padding-generation diagnostics.

    ``samples`` and ``padding_samples`` both have ``layout.dimension`` columns.
    ``attempted_count`` counts generated proposals and ``batches`` counts
    proposal batches or completed chains, depending on the sampler.

    Attributes
    ----------
    samples : FloatArray
        Design values with one sample per row.
    padding_samples : FloatArray
        Rejected or auxiliary padding designs with one sample per row.
    attempted_count : int
        Number of proposals generated by the sampler, including rejected rows.
    batches : int
        Number of proposal batches or completed chains, depending on the sampler.
    work_plan : SamplingWorkPlan or None
        Owned-work estimate used for admission. ``None`` means no plan was supplied.
    """

    samples: FloatArray
    padding_samples: FloatArray
    attempted_count: int
    batches: int
    work_plan: SamplingWorkPlan | None = None


def _sampling_options(
    options: Mapping[str, object] | None,
    name: str,
) -> dict[str, object]:
    """Copy and validate a sampler's scoped keyword options.

    Only the outer dictionary is new; its option values remain shared. This is a shallow copy.

    Parameters
    ----------
    options : mapping or None
        String-keyed method options. ``None`` supplies no options.
    name : str
        Parameter name used in validation errors.

    Returns
    -------
    dict
        Independent outer mapping whose values remain unchanged.
    """

    if options is None:
        return {}
    if not isinstance(options, Mapping) or not all(isinstance(option, str) for option in options):
        raise TypeError(f"{name} must be a string-keyed mapping or None")
    return dict(options)


def _sample_from_method(
    sampler: SamplingMethod,
    box: Box,
    number_samples: int,
    rng: np.random.Generator,
    options: Mapping[str, object],
) -> FloatArray:
    """Invoke a box sampler and validate its sample matrix.

    Parameters
    ----------
    sampler : SamplingMethod
        Function accepting a box, row count, generator, and scoped keyword options.
    box : Box
        Inclusive proposal bounds.
    number_samples : int
        Required row count.
    rng : numpy.random.Generator
        Generator passed to the sampler.
    options : mapping
        Keyword options forwarded to this sampler only.

    Returns
    -------
    FloatArray
        Finite in-box matrix with shape ``(number_samples, box.dimension)``.

    Raises
    ------
    ValueError
        The sampler returns invalid coordinates, shape, or bounds.

    Notes
    -----
    Proposal validation protects layout assembly before any membership classification.
    The sampler's distribution remains the caller's scientific choice.
    """

    points = as_float_array(sampler(box, number_samples, rng, **options), name="sampler samples")
    if points.shape != (number_samples, box.dimension) or not np.all(np.isfinite(points)):
        raise ValueError("sampler must return finite samples with the requested shape")
    if np.any(points < box.lower) or np.any(points > box.upper):
        raise ValueError("sampler samples must lie within the proposal box")
    return points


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
    sampler: SamplingMethod | None = None,
    sampling_method_options: Mapping[str, object] | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
    cancellation: Callable[[], bool] | None = None,
) -> SamplingResult:
    """Rejection-sample complete designs feasible in every component region.

    Draw proposals from component boxes and keep only designs inside every component region. This is
    rejection sampling.
    With uniform proposals, conditioning on acceptance gives a uniform distribution over the
    retained region.

    Parameters
    ----------
    regions : sequence of CandidateRegion
        One region per component in ``layout``.
    layout : ComponentLayout
        Complete, disjoint zero-based variable partition.
    number_samples : int
        Required number of accepted complete designs.
    rng : numpy.random.Generator
        Generator used for every proposal.
    maximum_padding : int, optional
        Maximum rejected complete designs retained as padding; ``None`` keeps
        all rejected rows encountered before the last accepted row.
    maximum_batches : int, default=1000
        Hard proposal-batch limit.
    maximum_evaluations : int, optional
        Hard total proposal count. Refills use only the remaining needed rows
        and remaining allowance.
    sample_design_space : bool, default=False
        Sample full region bounds instead of tighter sampling boxes.
    sampler : callable, optional
        Proposal sampler returning ``(batch_size, layout.dimension)``.
    sampling_method_options : mapping, optional
        Scoped keyword arguments forwarded only to ``sampler``.

    resource_policy : ResourceBudgetPolicy or None
        Optional variable, output-byte and generated-proposal-row controls.
        maximum_evaluations caps actual generated proposals across components;
        caller-owned configured function allocations are excluded from the estimate.
    cancellation : callable or None
        Cooperative zero-argument predicate checked before owned sampling work.

    Returns
    -------
    SamplingResult
        Accepted and rejected complete designs plus attempt diagnostics.

    Raises
    ------
    RuntimeError
        If limits are reached before collecting ``number_samples`` rows.
    """

    if len(regions) != len(layout.indices):
        raise ValueError("region and component counts differ")
    if not layout.require_complete:
        raise ValueError("all-feasible sampling requires a complete component partition")
    sample_design_space = _strict_logical(sample_design_space, "sample_design_space")
    _validate_sampling_limits(number_samples, maximum_padding, maximum_batches, maximum_evaluations)
    if cancellation is not None and not callable(cancellation):
        raise TypeError("cancellation must be callable or None")
    if resource_policy is not None:
        if not isinstance(resource_policy, ResourceBudgetPolicy):
            raise TypeError("resource_policy must be ResourceBudgetPolicy or None")
        maximum_evaluations = (
            min(maximum_evaluations, resource_policy.maximum_evaluations)
            if maximum_evaluations is not None
            else resource_policy.maximum_evaluations
        )
    _validate_sampling_limits(number_samples, maximum_padding, maximum_batches, maximum_evaluations)
    base_sampler = _sample_uniform if sampler is None else sampler
    if not callable(base_sampler):
        raise TypeError("sampler must be callable or None")
    sampler_options = _sampling_options(sampling_method_options, "sampling_method_options")
    plan = _sampling_plan(
        regions,
        layout,
        number_samples,
        maximum_evaluations
        if maximum_evaluations is not None
        else number_samples * maximum_batches * 1,
        maximum_padding,
        resource_policy,
    )
    if number_samples == 0:
        empty = np.empty((0, layout.dimension), dtype=float)
        return SamplingResult(empty, empty.copy(), 0, 0, plan)

    accepted: list[FloatArray] = []
    rejected: list[FloatArray] = []
    rejected_count = 0
    rejected_bytes = 0
    attempted = 0
    batches = 0
    need = number_samples
    lower = np.empty(layout.dimension, dtype=float)
    upper = np.empty(layout.dimension, dtype=float)
    for region, indices in zip(regions, layout.indices, strict=True):
        box = region.bounds if sample_design_space else region.sampling_box
        lower[indices] = box.lower
        upper[indices] = box.upper
    proposal_box = Box(lower, upper)
    while need > 0 and batches < maximum_batches:
        batch_size = need
        if maximum_evaluations is not None:
            batch_size = min(batch_size, maximum_evaluations - attempted)
        if batch_size <= 0:
            break
        _check_sampling_cancelled(cancellation)
        points = _sample_from_method(
            base_sampler,
            proposal_box,
            batch_size,
            rng,
            sampler_options,
        )
        if points.shape != (batch_size, layout.dimension) or np.any(~np.isfinite(points)):
            raise ValueError("sampler returned invalid complete-design samples")
        inside = np.ones(batch_size, dtype=bool)
        for region, indices in zip(regions, layout.indices, strict=True):
            inside &= region.classify(points[:, indices]).is_inside
        take = int(np.count_nonzero(inside))
        if take:
            accepted.append(points[inside])
        if take:
            accepted_positions = np.flatnonzero(inside)
            cutoff = int(accepted_positions[take - 1]) + 1
        else:
            cutoff = points.shape[0]
        if np.any(~inside[:cutoff]):
            candidate_padding = points[:cutoff][~inside[:cutoff]]
            if maximum_padding is not None:
                candidate_padding = candidate_padding[: max(maximum_padding - rejected_count, 0)]
            elif rejected_bytes + candidate_padding.nbytes > _MAXIMUM_UNBOUNDED_PADDING_BYTES:
                raise RuntimeError(
                    "unbounded padding retention exceeds the 256 MiB safety limit; "
                    "set maximum_padding explicitly"
                )
            if candidate_padding.size:
                rejected.append(candidate_padding)
                rejected_count += candidate_padding.shape[0]
                rejected_bytes += candidate_padding.nbytes
        need -= take
        attempted += batch_size
        batches += 1
    samples = np.vstack(accepted) if accepted else np.empty((0, layout.dimension), dtype=float)
    padding = np.vstack(rejected) if rejected else np.empty((0, layout.dimension), dtype=float)
    if need:
        raise RuntimeError("candidate-region sampling limit reached before filling the sample")
    return SamplingResult(samples, padding, attempted, batches, plan)


def sample_individual_feasible(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    number_samples: int,
    rng: np.random.Generator,
    *,
    maximum_padding: int | None = None,
    maximum_batches: int = 1_000,
    maximum_evaluations: int | None = None,
    maximum_evaluations_per_component: int | None = None,
    sample_design_space: bool = False,
    sampler: SamplingMethod | None = None,
    sampling_method_options: Mapping[str, object] | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
    cancellation: Callable[[], bool] | None = None,
    require_complete_component_partition: bool = True,
) -> SamplingResult:
    """Sample each component independently, then assemble complete design rows.

    Rejection sampling continues until each component has ``number_samples`` accepted rows.
    Rows with matching positions combine into full designs. Rejected local points supply optional
    padding.
    Fresh box proposals fill missing component values in padding rows, within the remaining proposal
    allowances.
    If an incomplete partition is permitted, uncovered columns remain ``NaN``.

    Each component accepts proposals only when they lie inside its region. This is rejection
    sampling, applied separately before assembling complete designs.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    layout : ComponentLayout
        Zero-based mapping from component to full-design coordinates.
    number_samples : int
        Number of feasible rows required from each component and therefore in
        the assembled full-design sample matrix.
    rng : np.random.Generator
        Random generator used for sampling. Sampling advances its state.
    maximum_padding : int | None
        Maximum retained padding rows. ``None`` permits retention within the internal byte safety
        limit.
    maximum_batches : int
        Maximum proposal batches permitted for each component.
    maximum_evaluations : int | None
        Hard operation total counting proposals across all components and
        padding completion.
    maximum_evaluations_per_component : int | None
        Additional optional proposal cap for each component.
    sample_design_space : bool
        Sample each outer design box instead of its current proposal box. Region membership still
        determines accepted rows.
    sampler : SamplingMethod | None
        Optional box sampling function. ``None`` selects uniform sampling.
    sampling_method_options : Mapping[str, object] | None
        Keyword options forwarded only to the sampling method.
    require_complete_component_partition : bool
        Require components to cover every design column. If false, uncovered columns remain ``NaN``.

    resource_policy : ResourceBudgetPolicy or None
        Optional variable, output-byte and generated-proposal-row controls.
        maximum_evaluations caps actual generated proposals across components;
        caller-owned configured function allocations are excluded from the estimate.
    cancellation : callable or None
        Cooperative zero-argument predicate checked before owned sampling work.


    Returns
    -------
    SamplingResult
        Complete design rows and assembled padding diagnostics.

    Raises
    ------
    RuntimeError
        If a component cannot supply enough feasible points within its limits.

    """

    if len(regions) != len(layout.indices):
        raise ValueError("region and component counts differ")
    require_complete_component_partition = _strict_logical(
        require_complete_component_partition,
        "require_complete_component_partition",
    )
    covered = np.unique(np.concatenate(layout.indices))
    complete = np.array_equal(covered, np.arange(layout.dimension))
    if require_complete_component_partition and not complete:
        raise ValueError("components must form a complete zero-based partition")
    sample_design_space = _strict_logical(sample_design_space, "sample_design_space")
    _validate_sampling_limits(number_samples, maximum_padding, maximum_batches, maximum_evaluations)
    if cancellation is not None and not callable(cancellation):
        raise TypeError("cancellation must be callable or None")
    if resource_policy is not None:
        if not isinstance(resource_policy, ResourceBudgetPolicy):
            raise TypeError("resource_policy must be ResourceBudgetPolicy or None")
        maximum_evaluations = (
            min(maximum_evaluations, resource_policy.maximum_evaluations)
            if maximum_evaluations is not None
            else resource_policy.maximum_evaluations
        )
    _validate_sampling_limits(number_samples, maximum_padding, maximum_batches, maximum_evaluations)
    _validate_sampling_limits(
        number_samples, None, maximum_batches, maximum_evaluations_per_component
    )
    base_sampler = _sample_uniform if sampler is None else sampler
    if not callable(base_sampler):
        raise TypeError("sampler must be callable or None")
    sampler_options = _sampling_options(sampling_method_options, "sampling_method_options")
    plan = _sampling_plan(
        regions,
        layout,
        number_samples,
        maximum_evaluations
        if maximum_evaluations is not None
        else number_samples * maximum_batches * len(regions),
        maximum_padding,
        resource_policy,
    )
    if number_samples == 0:
        empty = np.empty((0, layout.dimension), dtype=float)
        return SamplingResult(empty, empty.copy(), 0, 0, plan)

    samples = np.full((number_samples, layout.dimension), np.nan, dtype=float)
    padding_components: list[FloatArray] = []
    retained_padding_bytes = 0
    attempted_total = 0
    batches_total = 0
    attempted_components: list[int] = []
    for region, indices in zip(regions, layout.indices, strict=True):
        accepted: list[FloatArray] = []
        need = number_samples
        attempted = 0
        batches = 0
        rejected: list[FloatArray] = []
        rejected_count = 0
        while need and batches < maximum_batches:
            batch_size = need
            if maximum_evaluations is not None:
                batch_size = min(batch_size, maximum_evaluations - attempted_total - attempted)
            if maximum_evaluations_per_component is not None:
                batch_size = min(batch_size, maximum_evaluations_per_component - attempted)
            if batch_size <= 0:
                break
            box = region.bounds if sample_design_space else region.sampling_box
            _check_sampling_cancelled(cancellation)
            points = _sample_from_method(
                base_sampler,
                box,
                batch_size,
                rng,
                sampler_options,
            )
            if points.shape != (batch_size, indices.size) or np.any(~np.isfinite(points)):
                raise ValueError("sampler returned invalid component samples")
            inside = region.classify(points).is_inside
            take = int(np.count_nonzero(inside))
            if take:
                accepted.append(points[inside])
                accepted_positions = np.flatnonzero(inside)
                cutoff = int(accepted_positions[take - 1]) + 1
            else:
                cutoff = points.shape[0]
            if np.any(~inside[:cutoff]):
                candidate_padding = points[:cutoff][~inside[:cutoff]]
                if maximum_padding is not None:
                    candidate_padding = candidate_padding[
                        : max(maximum_padding - rejected_count, 0)
                    ]
                elif (
                    retained_padding_bytes + candidate_padding.nbytes
                    > _MAXIMUM_UNBOUNDED_PADDING_BYTES
                ):
                    raise RuntimeError(
                        "unbounded padding retention exceeds the 256 MiB safety limit; "
                        "set maximum_padding explicitly"
                    )
                if candidate_padding.size:
                    rejected.append(candidate_padding)
                    rejected_count += candidate_padding.shape[0]
                    retained_padding_bytes += candidate_padding.nbytes
            need -= take
            attempted += batch_size
            batches += 1
        if need:
            raise RuntimeError("candidate-region sampling limit reached before filling the sample")
        samples[:, indices] = np.vstack(accepted)
        component_padding = (
            np.vstack(rejected) if rejected else np.empty((0, indices.size), dtype=float)
        )
        padding_components.append(component_padding)
        attempted_components.append(attempted)
        attempted_total += attempted
        batches_total += batches
    padding_count = max((item.shape[0] for item in padding_components), default=0)
    if maximum_padding is not None:
        padding_count = min(padding_count, maximum_padding)
    # Padding is optional evidence: find the largest retained prefix whose
    # fresh fillers fit the operation and component allowances.
    low, high = 0, padding_count
    while low < high:
        proposed_count = (low + high + 1) // 2
        missing = [max(proposed_count - item.shape[0], 0) for item in padding_components]
        global_ok = (
            maximum_evaluations is None or attempted_total + sum(missing) <= maximum_evaluations
        )
        component_ok = maximum_evaluations_per_component is None or all(
            used + extra <= maximum_evaluations_per_component
            for used, extra in zip(attempted_components, missing, strict=True)
        )
        if global_ok and component_ok:
            low = proposed_count
        else:
            high = proposed_count - 1
    padding_count = low
    if (
        padding_count * layout.dimension * np.dtype(float).itemsize * 3 + retained_padding_bytes
        > _MAXIMUM_UNBOUNDED_PADDING_BYTES
    ):
        raise RuntimeError(
            "padding assembly exceeds the 256 MiB safety limit; reduce maximum_padding"
        )
    padding = np.full((padding_count, layout.dimension), np.nan, dtype=float)
    for component_padding, region, indices in zip(
        padding_components, regions, layout.indices, strict=True
    ):
        retained = min(component_padding.shape[0], padding_count)
        if retained:
            padding[:retained, indices] = component_padding[:retained]
        if retained < padding_count:
            box = region.bounds if sample_design_space else region.sampling_box
            attempted_total += padding_count - retained
            batches_total += 1
            padding[retained:, indices] = _sample_from_method(
                base_sampler,
                box,
                padding_count - retained,
                rng,
                sampler_options,
            )
    return SamplingResult(samples, padding, attempted_total, batches_total, plan)


def _sample_uniform(
    box: Box,
    number_samples: int,
    rng: np.random.Generator,
    **options: object,
) -> FloatArray:
    """Draw uniform box samples and reject unsupported keyword options."""
    if options:
        unknown = ", ".join(sorted(options))
        raise ValueError(f"uniform sampler does not accept options: {unknown}")
    return box.interpolate(rng.random((number_samples, box.dimension)))


def _validate_sampling_limits(
    number_samples: int,
    maximum_padding: int | None,
    maximum_batches: int,
    maximum_evaluations: int | None,
) -> None:
    """Validate rejection-sampling counts and optional hard limits."""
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
    resource_policy: ResourceBudgetPolicy | None = None,
    cancellation: Callable[[], bool] | None = None,
    boundary_refinement_steps: int = 8,
    sample_design_space: bool = False,
    direction_sampler: SamplingMethod | None = None,
    sampler: SamplingMethod | None = None,
    sampling_method_options: Mapping[str, object] | None = None,
    direction_sampler_options: Mapping[str, object] | None = None,
    boundary_locator: Callable[
        [CandidateRegion, FloatArray, FloatArray, Box, int], tuple[float, float]
    ]
    | None = None,
    selection: str = "max_distance",
    selection_strategy: Callable[[FloatArray, FloatArray, int, np.random.Generator], IntArray]
    | None = None,
    region_limit_line_search_options: int | Sequence[object] | Mapping[str, object] | None = None,
    selection_distance_options: Sequence[object] | Mapping[str, object] | None = None,
) -> SamplingResult:
    """Sample component regions with bounded set hit-and-run walks.

    Each component runs separately seeded chains. Known active designs supply
    seeds; if none is available, bounded rejection sampling locates a seed.
    A chain is a sequence of designs. A chord is a bounded line segment along
    a sampled direction. Each proposal draws a uniform position between the
    locator's chord endpoints, then must pass candidate-region membership.

    The default locator starts with box-ray endpoints. If an endpoint is
    outside the region, membership bisection shortens that ray to an approximate
    inside endpoint. This is a retained-chord approximation under a convex,
    single-interval assumption. Nonconvex searches do not enumerate disconnected
    line intervals. Holes can cause rejected proposals, and separated intervals
    can remain unexplored even though every returned point passes membership.

    Each chain requests up to ``steps_per_sample`` transitions. If attempts fail
    to find a valid proposal, end that chain early and return its current point.
    The result can repeat points or return an unchanged seed. Feasibility does
    not establish that every requested transition occurred.
    Default box draws and chord draws use stable endpoint interpolation. If a
    finite box has an unrepresentable width, the default chord calculation keeps
    finite physical ray steps before using unit coordinates. This preserves
    small physical movement in narrow coordinates. Custom boundary locators
    keep their physical signed-distance contract.

    Under the default rules, the next accepted point depends on the current point and newly sampled
    randomness. This is a Markov-chain walk. Finite walks and candidate selection can produce
    correlated or nonuniform samples; they do not guarantee independent uniform output.

    Parameters
    ----------
    regions : sequence of CandidateRegion
        One region per complete-layout component.
    layout : ComponentLayout
        Complete, disjoint variable partition.
    number_samples : int
        Number of final full designs.
    rng : numpy.random.Generator
        Generator for seeds, directions, chord positions, and selection.
    number_chains, number_candidate_samples : int, optional
        Alias controls for the candidate chain count per component. The latter
        takes precedence and must be at least ``number_samples``. If both are
        omitted, use ``10 * number_samples`` chains. More chains increase walk
        work and the selection pool; they do not guarantee better coverage.
    steps_per_sample : int, default=3
        Maximum requested transitions per chain. Failed direction/proposal
        attempts end the chain early at its current point, possibly its seed.
    maximum_direction_attempts : int, default=100
        Limit for finding each valid direction/proposal and any initial seed.
    boundary_refinement_steps : int, default=8
        Bisection iterations used when a box-ray endpoint lies outside the
        region. More iterations cost more membership checks and refine the
        detected chord endpoint; they do not find all disconnected intervals.
    sample_design_space : bool, default=False
        If true, initialize and bound chains with each region's outer design
        bounds instead of its potentially tighter sampling box.
    direction_sampler : callable, optional
        Direction sampler receiving a centered box with lower -1 and upper 1
        on every component coordinate, a count, and the generator. Returned
        directions are normalized before chord construction. This is the
        preferred name for the legacy ``sampler`` argument.
    sampler : callable, optional
        Legacy alias for ``direction_sampler``; supplying both raises an error.
    sampling_method_options : mapping, optional
        Legacy keyword options forwarded to the direction sampler.
    direction_sampler_options : mapping, optional
        Preferred keyword options forwarded to the direction sampler;
        supplying both option mappings raises an error.
    boundary_locator : callable, optional
        Returns lower and upper signed chord distances for a region, current
        point, unit direction, bounding box, and refinement-step count.
    selection : {"max_distance", "random"}, default="max_distance"
        Policy for reducing chain endpoints to requested samples. Max-distance
        greedily chooses the largest nearest distance to seeds and earlier
        selections. Random chooses distinct chain indices without that coverage
        preference. Neither guarantees independent uniform finite-walk output.
    selection_strategy : callable, optional
        Custom selector returning ``number_samples`` distinct zero-based
        indices into the candidate-chain rows.
    region_limit_line_search_options : int, sequence, or mapping, optional
        Compatibility form for overriding ``boundary_refinement_steps``.
    selection_distance_options : sequence or mapping, optional
        Name-value controls for maximum-distance selection, including
        normalization, SciPy metric name, and metric keyword arguments.
        Defaults use Euclidean distance after scaling pooled seeds and chain
        endpoints by each coordinate range. Equal fractions of nonzero ranges
        then have equal weight; changing this policy can change selected rows.

    resource_policy : ResourceBudgetPolicy or None
        Optional variable, output-byte and generated-proposal-row controls.
        maximum_evaluations caps actual generated proposals across components;
        caller-owned configured function allocations are excluded from the estimate.
    cancellation : callable or None
        Cooperative zero-argument predicate checked before owned sampling work.

    Returns
    -------
    SamplingResult
        Selected feasible full designs, no padding rows, and proposal/chain
        diagnostics. Repeated designs and unchanged seeds can occur.

    Raises
    ------
    RuntimeError
        If no feasible seed can be found.
    ValueError
        If limits, layout, strategy options, or caller-supplied configured function outputs are
        invalid.

    Notes
    -----
    The default selection uses
    :func:`designopt.core.regions.select_max_distance`. It first compares every
    candidate with the seed set, then updates nearest distances after each
    choice. This greedy rule seeks spread without globally optimizing the final
    set. More chains increase these distance comparisons as well as walk work.
    Random selection removes this explicit coverage objective and its distance
    work, while retaining the same finite-walk limitations.
    Longer walks can explore farther but cost more direction and membership
    work. Their finite length does not establish convergence to a uniform
    distribution. Disconnected or narrow geometry can restrict exploration.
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
    sample_design_space = _strict_logical(sample_design_space, "sample_design_space")
    requested_candidates = (
        number_candidate_samples if number_candidate_samples is not None else number_chains
    )
    chain_count = 10 * number_samples if requested_candidates is None else requested_candidates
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
    if sampling_method_options is not None and direction_sampler_options is not None:
        raise ValueError("provide sampling_method_options or direction_sampler_options, not both")
    direction_options = _sampling_options(
        (
            direction_sampler_options
            if direction_sampler_options is not None
            else sampling_method_options
        ),
        "direction_sampler_options",
    )
    locate_boundary = _region_chord if boundary_locator is None else boundary_locator
    if not callable(sample_direction) or not callable(locate_boundary):
        raise TypeError("direction sampler and boundary_locator must be callable")
    if selection_strategy is not None and not callable(selection_strategy):
        raise TypeError("selection_strategy must be callable or None")
    normalize_selection, selection_metric, distance_options = _selection_distance_config(
        selection_distance_options
    )
    if cancellation is not None and not callable(cancellation):
        raise TypeError("cancellation must be callable or None")
    generated_limit = (
        (
            len(regions)
            * (max(chain_count * 2, 16) + chain_count * steps_per_sample)
            * maximum_direction_attempts
        )
        if number_samples
        else 0
    )
    if resource_policy is not None and not isinstance(resource_policy, ResourceBudgetPolicy):
        raise TypeError("resource_policy must be ResourceBudgetPolicy or None")
    effective_generated_limit = (
        min(generated_limit, resource_policy.maximum_evaluations)
        if resource_policy is not None
        else generated_limit
    )
    plan = _sampling_plan(
        regions,
        layout,
        number_samples,
        effective_generated_limit,
        0,
        resource_policy,
        maximum_batch_rows=max(chain_count * 2, 16) if number_samples else 0,
        maximum_classification_checks=(2 * boundary_refinement_steps + 3)
        if boundary_locator is None
        else 1,
        additional_owned_bytes=chain_count * layout.dimension * 16 if number_samples else 0,
    )
    if number_samples == 0:
        empty = np.empty((0, layout.dimension), dtype=float)
        return SamplingResult(empty, empty.copy(), 0, 0, plan)
    samples = np.empty((number_samples, layout.dimension), dtype=float)
    attempted = 0
    batches = 0
    for region, indices in zip(regions, layout.indices, strict=True):
        box = region.bounds if sample_design_space else region.sampling_box
        definition = region.definition
        active = (
            definition.samples[definition.is_inside]
            if definition is not None
            else np.empty((0, indices.size), dtype=float)
        )
        seeds = (
            active[region.classify(active).is_inside]
            if active.size
            else np.empty((0, indices.size))
        )
        if seeds.shape[0] == 0:
            for _ in range(maximum_direction_attempts):
                _check_sampling_cancelled(cancellation)
                count = max(chain_count * 2, 16)
                if resource_policy is not None:
                    count = min(count, resource_policy.maximum_evaluations - attempted)
                if count <= 0:
                    raise RuntimeError("hit-and-run evaluation budget exhausted")
                candidates = box.interpolate(rng.random((count, indices.size)))
                attempted += candidates.shape[0]
                inside = candidates[region.classify(candidates).is_inside]
                if inside.shape[0]:
                    seeds = inside
                    break
            if seeds.shape[0] == 0:
                raise RuntimeError("could not find a feasible hit-and-run seed")
        seed_indices = rng.integers(0, seeds.shape[0], chain_count)
        chains = seeds[seed_indices].copy()
        free_coordinates = box.upper > box.lower
        for chain_index in range(chain_count):
            current = chains[chain_index]
            for _ in range(steps_per_sample):
                moved = False
                for _ in range(maximum_direction_attempts):
                    _check_sampling_cancelled(cancellation)
                    if (
                        resource_policy is not None
                        and attempted >= resource_policy.maximum_evaluations
                    ):
                        raise RuntimeError("hit-and-run evaluation budget exhausted")
                    direction_sample = _sample_from_method(
                        sample_direction,
                        Box(-np.ones(indices.size), np.ones(indices.size)),
                        1,
                        rng,
                        direction_options,
                    )
                    if direction_sample.shape != (1, indices.size) or np.any(
                        ~np.isfinite(direction_sample)
                    ):
                        raise ValueError("direction_sampler returned invalid directions")
                    attempted += 1
                    direction = direction_sample[0].copy()
                    direction[~free_coordinates] = 0.0
                    largest = float(np.max(np.abs(direction)))
                    if largest == 0.0:
                        if not np.any(free_coordinates) and np.any(direction_sample != 0.0):
                            moved = True
                            break
                        continue
                    direction /= largest
                    norm = np.linalg.norm(direction)
                    direction /= norm
                    if boundary_locator is None and np.any(~np.isfinite(box.lengths)):
                        left, right = _wide_chord_endpoints(
                            region, current, direction, box, boundary_refinement_steps
                        )
                    else:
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
                        left = np.clip(current + chord_lower * direction, box.lower, box.upper)
                        right = np.clip(current + chord_upper * direction, box.lower, box.upper)
                    # One common fraction keeps the proposal on the chord. Stable
                    # convex interpolation avoids forming a wide endpoint difference.
                    fraction = rng.random()
                    chord_box = Box(np.minimum(left, right), np.maximum(left, right))
                    fractions = np.where(left <= right, fraction, 1.0 - fraction)[None, :]
                    proposal = chord_box.interpolate(fractions)[0]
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
        if (
            selected.shape != (number_samples,)
            or np.any((selected < 0) | (selected >= chain_count))
            or np.unique(selected).size != selected.size
        ):
            raise ValueError("selection_strategy returned invalid candidate indices")
        samples[:, indices] = chains[selected]
    return SamplingResult(samples, np.empty((0, layout.dimension)), attempted, batches, plan)


def _wide_chord_endpoints(
    region: CandidateRegion,
    current: FloatArray,
    direction: FloatArray,
    box: Box,
    refinement_steps: int,
) -> tuple[FloatArray, FloatArray]:
    """Find finite physical chord endpoints through bounded unit coordinates.

    Parameters
    ----------
    region : CandidateRegion
        Candidate whose membership bounds each endpoint.
    current, direction : FloatArray
        In-box physical chain point and a finite nonzero physical direction.
    box : Box
        Finite proposal bounds, possibly with an unrepresentable side length.
    refinement_steps : int
        Existing fixed bisection depth for excluded endpoints.

    Returns
    -------
    tuple of numpy.ndarray and numpy.ndarray
        Lower and upper physical endpoints on the same directed line.

    First use physical ray distances when they are finite. A narrow coordinate
    can bound the physical step even when another coordinate has a wide range.
    Otherwise convert the direction with logarithmic width ratios, then clip
    and refine inside [0,1]. Injected locators retain their physical contract.
    """
    with np.errstate(over="ignore"):
        limits, _ = region_limit_line_search(
            None,
            np.vstack((current, current)),
            np.vstack((-direction, direction)),
            box,
        )
    if np.all(np.isfinite(limits)):
        # Preserve small physical movement that unit-box coordinates can lose
        # beside a much wider coordinate. The ray parameter remains finite.
        with np.errstate(over="ignore"):
            lower, upper = _region_chord(region, current, direction, box, refinement_steps)
        return (
            np.clip(current + lower * direction, box.lower, box.upper),
            np.clip(current + upper * direction, box.lower, box.upper),
        )
    free = box.lower < box.upper
    nonzero = free & (direction != 0.0)
    widths = box.lengths
    with np.errstate(divide="ignore"):
        log_widths = np.log(widths)
    wide = ~np.isfinite(widths)
    log_widths[wide] = np.log(box.upper[wide] / 2.0 - box.lower[wide] / 2.0) + np.log(2.0)
    magnitude = np.log(np.abs(direction[nonzero])) - log_widths[nonzero]
    ray = np.zeros(box.dimension)
    ray[nonzero] = np.sign(direction[nonzero]) * np.exp(magnitude - np.max(magnitude))
    origin = box.unit_coordinates(current[None, :])[0]
    limits, _ = region_limit_line_search(
        None,
        np.vstack((origin, origin)),
        np.vstack((-ray, ray)),
        Box(np.zeros(box.dimension), np.ones(box.dimension)),
    )
    endpoints = []
    for signed_limit in (-float(limits[0]), float(limits[1])):
        endpoint = np.clip(origin + signed_limit * ray, 0.0, 1.0)
        if not region.classify(box.interpolate(endpoint[None, :])).is_inside[0]:
            inside, outside = 0.0, 1.0
            for _ in range(refinement_steps):
                midpoint = (inside + outside) / 2.0
                unit = origin + midpoint * (endpoint - origin)
                if region.classify(box.interpolate(unit[None, :])).is_inside[0]:
                    inside = midpoint
                else:
                    outside = midpoint
            endpoint = origin + inside * (endpoint - origin)
        endpoints.append(box.interpolate(endpoint[None, :])[0])
    return endpoints[0], endpoints[1]


def _region_chord(
    region: CandidateRegion,
    current: FloatArray,
    direction: FloatArray,
    box: Box,
    refinement_steps: int,
) -> tuple[float, float]:
    """Return signed physical chord distances around an inside point.

    Parameters
    ----------
    region : CandidateRegion
        Region queried at box endpoints and refinement points.
    current : FloatArray
        Inside physical point with shape ``(box.dimension,)``.
    direction : FloatArray
        Finite nonzero physical direction. Unit length makes distances Euclidean lengths.
    box : Box
        Proposal bounds containing ``current``.
    refinement_steps : int
        Positive bisection depth for an endpoint outside the region.

    Returns
    -------
    tuple of float and float
        Nonpositive lower and nonnegative upper ray parameters. Finite-width box rays give
        finite limits. Unrepresentable widths use :func:`_wide_chord_endpoints`.

    Notes
    -----
    First find each box-ray endpoint. If it is outside, bisect between it and the inside seed.
    Keep the inside half after each membership query. For a nonconvex region, this search does not
    enumerate every disconnected interval on the line. Each sampled proposal is checked again.
    """
    if not np.any(direction) or np.any(~np.isfinite(direction)):
        raise ValueError("direction must be finite and nonzero")
    if np.any(current < box.lower) or np.any(current > box.upper):
        raise ValueError("current must lie within the chord box")
    limits, _ = region_limit_line_search(
        None,
        np.vstack((current, current)),
        np.vstack((-direction, direction)),
        box,
    )
    chord_lower, chord_upper = -float(limits[0]), float(limits[1])

    def inside_limit(limit: float) -> float:
        """Return the signed scalar limit used by a region chord search.

        Parameters
        ----------
        limit : float
            Signed chord distance from the current point along the unit direction.

        Returns
        -------
        float
            Signed scalar distance to the active region boundary.
        """
        endpoint = current + limit * direction
        if region.classify(endpoint[None, :]).is_inside[0]:
            return limit
        inside_t = 0.0
        outside_t = limit
        for _ in range(refinement_steps):
            midpoint = inside_t / 2.0 + outside_t / 2.0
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
    """Parse scoped selection options into normalized SciPy distance controls.

    Parameters
    ----------
    options : sequence, mapping, or None
        Mapping or alternating name-value pairs. ``None`` selects normalized Euclidean distance.

    Returns
    -------
    tuple of bool, str, and mapping or None
        Coordinate-normalization flag, metric name, and remaining metric keyword arguments.

    Notes
    -----
    Case, underscores, and hyphens do not distinguish option names.
    The selector applies these controls when comparing candidate distances to retained seeds.
    """

    if options is None:
        return True, "euclidean", None
    if isinstance(options, Mapping):
        supplied = dict(options)
    elif isinstance(options, Sequence) and not isinstance(options, (str, bytes)):
        values = tuple(options)
        if len(values) % 2 or not all(isinstance(name, str) for name in values[::2]):
            raise ValueError("selection_distance_options must contain name-value pairs")
        supplied = {str(name): value for name, value in zip(values[::2], values[1::2], strict=True)}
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
