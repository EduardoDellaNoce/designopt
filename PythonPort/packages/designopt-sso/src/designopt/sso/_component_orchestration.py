"""Prepare, run, and summarize component solution space optimization (SSO).

Exploration grows component regions before sampling. Consolidation samples their current geometry.
Evaluated labels guide trimming of the Cartesian product. Shape and padding rows support its
construction.
Retained records preserve selected arrays and timing data for later analysis.
The Cartesian product combines one local design from every component into a full design.
Shape rows define region boundaries. Padding rows supplement geometry construction without new model
evaluation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import copy
import inspect
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from time import perf_counter

import numpy as np

from ._component_convergence import _component_converged, _component_geometry_evidence
from ._component_regions import (
    _combined_sampling_box,
    _component_measures,
    _initial_component_regions,
    sample_component_shapes,
)
from ._component_trimming import (
    ComponentTrimResult,
    CutDiagnostics,
    _component_leanness_pass,
    _TrimWork,
    balanced_component_choice,
    preserve_viable_cut_cost,
    trim_components,
)
from ._geometry_policy import GeometryEvidence, GeometryUnavailableError
from ._iteration import _change_ratio, _common_metric_fields, _retained_fields, _stage_times
from ._sample_contracts import _points, _trim_inputs
from ._work import ModelWorkLimitError, _ModelWorkBudget, _SamplingWork
from ._workflow_policy import (
    _adapt_growth,
    _reconcile_termination,
    _require_trimmer_budget,
    _trimming_pass_limit,
    _validate_trimming_work,
)
from .box import (
    sample_box,
    trimming_order,
)
from .evaluation import DesignEvaluator, evaluate, label_evaluation
from .models import (
    BoolArray,
    Box,
    ComponentIterationRecord,
    ComponentOptimizationResult,
    ComponentRunMetrics,
    ComponentSsoOptions,
    DesignEvaluation,
    DesignLabels,
    FloatArray,
    IterationTimings,
    LeannessPolicy,
    OptimizationPhase,
    SsoTerminationReason,
    TrimmingOrderMode,
)
from .regions import (
    CandidateRegion,
    ComponentLayout,
    CornerRemovalRegion,
    PlanarRegion,
    SamplingResult,
    sample_individual_feasible,
)
from .regions.geometry import geometry_change_evidence, geometry_is_subset
from .regions.sampling import _validate_sampling_limits

_LOGGER = logging.getLogger("designopt.sso.component")


def _adjust_padding(
    padding: FloatArray,
    sampling_box: Box,
    minimum: int,
    maximum: int | None,
    sampler: Callable[[Box, int, np.random.Generator], FloatArray],
    rng: np.random.Generator,
    work: _SamplingWork,
) -> FloatArray:
    """Trim or extend padding while admitting proposals and allocation first.

    Parameters
    ----------
    padding : FloatArray
        Existing complete padding rows.
    sampling_box : Box
        Bounds for supplemental full-design sampling.
    minimum, maximum : int and int or None
        Required padding rows and retained-row ceiling.
    sampler : callable
        Generates the requested complete rows without model evaluation.
    rng : numpy.random.Generator
        Generator advanced by supplemental sampling.
    work : _SamplingWork
        Shared proposal counter and allocation policy for the complete operation.
        Its retained rows include primary samples held during padding assembly.

    Returns
    -------
    FloatArray
        Retained padding with the requested minimum rows.

    Raises
    ------
    OverflowError
        If supplemental work or the owned matrix exceeds its resource limit.
    ValueError
        If padding limits conflict or the sampler returns invalid rows.
    """
    if maximum is not None and minimum > maximum:
        raise ValueError("minimum_padding must not exceed maximum_padding")
    adjusted = padding if maximum is None else padding[:maximum]
    missing = max(0, minimum - adjusted.shape[0])
    work.policy.require_allocation(
        work.retained_rows + adjusted.shape[0] + missing, sampling_box.dimension
    )
    if missing:
        work.require(missing)
        supplement = _points(
            sampler(sampling_box, missing, rng), sampling_box.dimension, "padding_sampler samples"
        )
        if supplement.shape != (missing, sampling_box.dimension) or np.any(
            ~np.isfinite(supplement)
        ):
            raise ValueError("padding_sampler returned invalid samples")
        if np.any(supplement < sampling_box.lower) or np.any(supplement > sampling_box.upper):
            raise ValueError("padding_sampler samples must lie inside sampling_box")
        work.charge(missing, 1)
        adjusted = np.vstack((adjusted, supplement))
    return adjusted


def _concatenate_labels(first: DesignLabels, second: DesignLabels) -> DesignLabels:
    """Concatenate two aligned label batches along their sample axis."""
    return DesignLabels(
        *(
            np.concatenate((getattr(first, name), getattr(second, name)))
            for name in (
                "score",
                "is_good_performance",
                "is_physically_feasible",
                "is_acceptable",
                "is_useful",
            )
        )
    )


def _unavailable_trim(regions: Sequence[CandidateRegion], status: str) -> ComponentTrimResult:
    """Return an incomplete no-cut trim that keeps the last accepted component regions.

    Use this result when a trimmed region cannot be measured.
    The orchestrator then keeps regions that already have a measure, and stops with ``status``.
    """
    return ComponentTrimResult(
        tuple(regions),
        _component_measures(regions),
        (None,) * len(regions),
        passes_completed=0,
        search_complete=False,
        trimming_geometry_evidence=(GeometryEvidence(None, False, status),),
    )


def _trim_with_options(
    samples: FloatArray,
    viable: BoolArray,
    acceptable: BoolArray,
    score: FloatArray,
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    options: ComponentSsoOptions,
    rng: np.random.Generator,
) -> tuple[ComponentTrimResult, float]:
    """Invoke configured/default component trimming strategies consistently.

    Returns
    -------
    result : ComponentTrimResult
        Trimmed regions, component measures, and cut diagnostics.
    order_seconds : float
        Wall-clock seconds spent computing the removal order, reported
        separately so callers can record the trimming-order stage.
    """
    orderer = trimming_order if options.trimming_orderer is None else options.trimming_orderer
    trimmer: Callable[..., ComponentTrimResult] = (
        trim_components if options.trimmer is None else options.trimmer
    )
    try:
        declared_controls: Mapping[str, inspect.Parameter] = inspect.signature(trimmer).parameters
    except (TypeError, ValueError):
        declared_controls = {}
    native_controls = {
        name: value
        for name, value in {
            "geometry_work": options.geometry_work,
            "resources": options.resources,
            "retain_diagnostics": options.save_trimming_diagnostics,
        }.items()
        if name in declared_controls
    }
    start = perf_counter()
    order = orderer(
        ~acceptable,
        score,
        mode=options.trimming_order,
        rng=rng,
    )
    order_seconds = perf_counter() - start
    _, _, order = _trim_inputs(samples, viable, order, layout.dimension, "is_viable")
    result = trimmer(
        samples,
        viable,
        order,
        regions,
        layout,
        cut_cost=options.cut_cost or preserve_viable_cut_cost,
        component_choice=options.component_choice or balanced_component_choice,
        optimal_choice=options.optimal_choice,
        passes=options.trimming_passes,
        **native_controls,
        **(
            {"maximum_passes": _trimming_pass_limit(trimmer, options.maximum_trimming_passes)}
            if options.maximum_trimming_passes is not None
            else {}
        ),
    )
    _validate_trimming_work(result, options.maximum_trimming_passes)
    if not isinstance(result, ComponentTrimResult) or len(result.regions) != len(regions):
        raise ValueError("trimmer must return a ComponentTrimResult with one region per component")
    values = np.asarray(result.component_measure)
    if (
        values.shape != (len(regions),)
        or np.iscomplexobj(values)
        or np.any(~np.isfinite(values))
        or np.any(values < 0)
    ):
        raise ValueError("trimmer component_measure must contain finite nonnegative real values")
    for proposed, prior, indices in zip(result.regions, regions, layout.indices, strict=True):
        if proposed.bounds.dimension != indices.size or not np.array_equal(
            proposed.bounds.as_array(), prior.bounds.as_array()
        ):
            raise ValueError("trimmer region bounds must preserve the input component domain")
        if options.trimmer is not None and not geometry_is_subset(
            proposed, prior, policy=options.geometry_work
        ):
            raise ValueError("trimmer region must be contained within the input candidate")
    if options.trimmer is not None:
        inside = np.logical_and.reduce(
            [
                region.classify(samples[:, indices]).is_inside
                for region, indices in zip(result.regions, layout.indices, strict=True)
            ]
        )
        result = replace(
            result,
            residual_exclusions=int(np.count_nonzero(inside[np.unique(order)])),
            final_viable_inside=int(np.count_nonzero(inside & viable)),
            final_nonexcluded_inside=int(np.count_nonzero(inside & acceptable)),
        )
    return result, order_seconds


def _component_iteration_record(
    *,
    phase: OptimizationPhase,
    rate: float | None,
    requested: int,
    samples: FloatArray,
    evaluation_data: DesignEvaluation,
    labels: DesignLabels,
    acceptable_count: int,
    useful_count: int,
    joint_count: int,
    purity: float,
    before_measure: FloatArray,
    after_measure: FloatArray,
    padding: FloatArray,
    padding_used: FloatArray,
    shape_samples: FloatArray,
    before_box: Box,
    after_box: Box,
    before_regions: tuple[CandidateRegion, ...],
    after_regions: tuple[CandidateRegion, ...],
    trimming_diagnostics: tuple[CutDiagnostics, ...],
    timings: IterationTimings,
    options: ComponentSsoOptions,
    trimming_result: ComponentTrimResult | None = None,
    sampler_proposals: int = 0,
    sampler_batches: int = 0,
    reused_samples: int = 0,
    geometry_evidence: tuple[GeometryEvidence, ...] = (),
) -> ComponentIterationRecord:
    """Build one retained component trace record from an executed iteration."""

    return ComponentIterationRecord(
        phase=phase,
        growth_rate=rate,
        number_evaluated_samples=requested,
        number_good_designs=int(np.count_nonzero(labels.is_good_performance)),
        number_physically_feasible_designs=int(np.count_nonzero(labels.is_physically_feasible)),
        number_acceptable_and_useful_designs=joint_count,
        number_acceptable_designs=acceptable_count,
        number_useful_designs=useful_count,
        measure_before_trim=float(np.prod(before_measure)),
        measure_after_trim=float(np.prod(after_measure)),
        purity=purity,
        **_retained_fields(samples, evaluation_data, labels, options),
        timings=timings,
        component_measure_before_trim=before_measure,
        component_measure_after_trim=after_measure,
        padding_samples=(padding_used if options.save_padding_samples else None),
        sampling_box_before_trim=(
            before_box if options.save_sampling_box_before_trim or options.save_spaces else None
        ),
        sampling_box_after_trim=(
            after_box if options.save_sampling_box_after_trim or options.save_spaces else None
        ),
        candidate_regions_before_trim=(
            before_regions
            if options.save_candidate_regions_before_trim or options.save_spaces
            else None
        ),
        candidate_regions_after_trim=(
            after_regions
            if options.save_candidate_regions_after_trim or options.save_spaces
            else None
        ),
        trimming_diagnostics=(
            trimming_diagnostics[: options.resources.maximum_diagnostics]
            if options.save_trimming_diagnostics
            else ()
        ),
        number_padding_samples_generated=padding.shape[0],
        number_padding_samples_used=padding_used.shape[0],
        number_shape_samples_used=shape_samples.shape[0],
        trimming_search_complete=(trimming_result.search_complete if trimming_result else None),
        geometry_evidence=geometry_evidence,
        geometry_tie_evidence=(trimming_result.geometry_tie_evidence if trimming_result else ()),
        trimming_geometry_evidence=(
            trimming_result.trimming_geometry_evidence if trimming_result else ()
        ),
        trimming_passes_completed=(trimming_result.passes_completed if trimming_result else None),
        residual_exclusions=(trimming_result.residual_exclusions if trimming_result else None),
        sampler_proposals=sampler_proposals,
        sampler_batches=sampler_batches,
        number_reused_samples=reused_samples,
        trimming_candidates_proposed=(
            trimming_result.candidates_proposed if trimming_result else 0
        ),
        trimming_candidates_completed=(
            trimming_result.candidates_completed if trimming_result else 0
        ),
        trimming_diagnostics_generated=(
            trimming_result.diagnostics_generated if trimming_result else 0
        ),
    )


@dataclass(frozen=True, slots=True)
class _PreparedComponentTrim:
    """Aligned sample groups and timings prepared for component trimming."""

    samples: FloatArray
    acceptable: BoolArray
    useful: BoolArray
    score: FloatArray
    is_padding: BoolArray
    is_shape: BoolArray
    padding_used: FloatArray
    shape_samples: FloatArray
    considered_samples: FloatArray
    considered_labels: DesignLabels
    shape_seconds: float
    prepare_seconds: float


def _prepare_component_trim(
    phase: OptimizationPhase,
    samples: FloatArray,
    labels: DesignLabels,
    padding: FloatArray,
    before_regions: tuple[CandidateRegion, ...],
    layout: ComponentLayout,
    sampling_box: Box,
    options: ComponentSsoOptions,
    rng: np.random.Generator,
    previous_samples: FloatArray,
    previous_labels: DesignLabels | None,
    shape_sampler: Callable[..., object],
    sampling_work: _SamplingWork,
) -> _PreparedComponentTrim:
    """Combine current, reused, shape, and padding samples for one trim pass."""

    considered_samples = samples
    considered_labels = labels
    if (
        phase is OptimizationPhase.CONSOLIDATION
        and options.reuse_previous_samples
        and previous_labels is not None
    ):
        options.resources.require_rows(previous_samples.shape[0], "maximum_reused_rows")
        options.resources.require_allocation(
            previous_samples.shape[0] + samples.shape[0], samples.shape[1]
        )
        considered_samples = np.vstack((previous_samples, samples))
        considered_labels = _concatenate_labels(previous_labels, labels)
    shape_samples = np.empty((0, samples.shape[1]), dtype=float)
    shape_seconds = 0.0
    use_shapes = (
        options.use_shape_samples_exploration
        if phase is OptimizationPhase.EXPLORATION
        else options.use_shape_samples_consolidation
    )
    if use_shapes:
        start = perf_counter()
        shape_type = (
            options.shape_type_exploration
            if phase is OptimizationPhase.EXPLORATION
            else options.shape_type_consolidation
        )
        sampling_work.retained_rows = considered_samples.shape[0] + (
            padding.shape[0] if options.use_padding else 0
        )
        native_shape_sampler = inspect.unwrap(shape_sampler)
        while isinstance(native_shape_sampler, partial):
            native_shape_sampler = inspect.unwrap(native_shape_sampler.func)
        shape_samples = _points(
            shape_sampler(
                before_regions,
                layout,
                sampling_box,
                shape_type,
                rng,
                **(
                    {
                        "maximum_shape_samples": options.maximum_shape_samples,
                        "candidate_sampler": options.candidate_sampler,
                        "work": sampling_work,
                    }
                    if native_shape_sampler is sample_component_shapes
                    else {}
                ),
            ),
            samples.shape[1],
            "shape_sampler samples",
        )
        if (
            shape_samples.ndim != 2
            or shape_samples.shape[1] != samples.shape[1]
            or np.any(~np.isfinite(shape_samples))
        ):
            raise ValueError("shape_sampler returned invalid samples")
        if (
            options.maximum_shape_samples is not None
            and shape_samples.shape[0] > options.maximum_shape_samples
        ):
            raise ValueError("shape samples exceed maximum_shape_samples")
        if np.any(shape_samples < sampling_box.lower) or np.any(shape_samples > sampling_box.upper):
            raise ValueError("shape_sampler samples must lie inside sampling_box")
        shape_seconds = perf_counter() - start
    start = perf_counter()
    trim_rows = (
        considered_samples.shape[0]
        + shape_samples.shape[0]
        + (padding.shape[0] if options.use_padding else 0)
    )
    options.resources.require_rows(trim_rows, "maximum_trim_rows")
    options.resources.require_allocation(trim_rows, samples.shape[1])
    trimming_samples = considered_samples
    trimming_acceptable = considered_labels.is_acceptable.copy()
    trimming_useful = considered_labels.is_useful.copy()
    trimming_score = considered_labels.score.copy()
    trimming_padding = np.zeros(considered_samples.shape[0], dtype=bool)
    trimming_shape = np.zeros(considered_samples.shape[0], dtype=bool)
    if shape_samples.shape[0]:
        shape_useful = (
            options.shape_samples_useful_exploration
            if phase is OptimizationPhase.EXPLORATION
            else options.shape_samples_useful_consolidation
        )
        trimming_samples = np.vstack((trimming_samples, shape_samples))
        trimming_acceptable = np.concatenate(
            (trimming_acceptable, np.ones(shape_samples.shape[0], dtype=bool))
        )
        trimming_useful = np.concatenate(
            (trimming_useful, np.full(shape_samples.shape[0], shape_useful, dtype=bool))
        )
        trimming_score = np.concatenate(
            (trimming_score, np.zeros(shape_samples.shape[0], dtype=float))
        )
        trimming_padding = np.concatenate(
            (trimming_padding, np.ones(shape_samples.shape[0], dtype=bool))
        )
        trimming_shape = np.concatenate(
            (trimming_shape, np.ones(shape_samples.shape[0], dtype=bool))
        )
    padding_used = np.empty((0, samples.shape[1]), dtype=float)
    if options.use_padding and padding.shape[0]:
        padding_used = padding
        trimming_samples = np.vstack((trimming_samples, padding))
        trimming_acceptable = np.concatenate(
            (trimming_acceptable, np.ones(padding.shape[0], dtype=bool))
        )
        trimming_useful = np.concatenate((trimming_useful, np.zeros(padding.shape[0], dtype=bool)))
        trimming_score = np.concatenate((trimming_score, -np.ones(padding.shape[0], dtype=float)))
        trimming_padding = np.concatenate((trimming_padding, np.ones(padding.shape[0], dtype=bool)))
        trimming_shape = np.concatenate((trimming_shape, np.zeros(padding.shape[0], dtype=bool)))
    return _PreparedComponentTrim(
        trimming_samples,
        trimming_acceptable,
        trimming_useful,
        trimming_score,
        trimming_padding,
        trimming_shape,
        padding_used,
        shape_samples,
        considered_samples,
        considered_labels,
        shape_seconds,
        perf_counter() - start,
    )


def optimize_components(
    evaluator: DesignEvaluator | Callable[[FloatArray], object],
    initial_design: Box | object | Sequence[CandidateRegion],
    design_space: Box,
    component_layout: ComponentLayout,
    *,
    options: ComponentSsoOptions | None = None,
    rng: np.random.Generator | None = None,
) -> ComponentOptimizationResult:
    """Approximate a Cartesian component solution space with stochastic solution space optimization
    (SSO).
    Stochastic means the method draws random samples to estimate acceptable regions.
    The Cartesian product contains every combination of the component designs.
    Shape rows describe boundaries; padding rows supplement construction without new model
    evaluations.

    Parameters
    ----------
    evaluator : DesignEvaluator or callable
        Evaluates full design rows, with one sample per row and returns coercible deficits.
    initial_design : Box, array-like, or sequence of CandidateRegion
        Initial full-design point/box or one initialized/uninitialized region
        per component.  A bound array uses shape ``(2, n_variables)``.
    design_space : Box
        Read-only full-design exploration bounds.
    component_layout : ComponentLayout
        Complete zero-based partition mapping local component coordinates into
        full designs.
    options : ComponentSsoOptions, optional
        Sampling, padding, shape, trimming, convergence, and retention policy.
    rng : numpy.random.Generator, optional
        Explicit generator, taking precedence over ``options.random_state``.

    Returns
    -------
    ComponentOptimizationResult
        Final candidate-region tuple, component indices, initial random number generator (RNG)
        state,
        effective options, and chronological iteration records.

    Notes
    -----
    Exploration expands regions; consolidation samples without growth. Shape
    points and optionally reused prior samples supplement candidate samples.
    Both phases default to fixed iteration counts, subject to other stopping
    conditions and budgets. Disable a phase's fixed switch to permit its
    convergence criterion. Exploration needs a completed trim, sufficient
    purity, and complete small geometry comparisons for every component.
    Consolidation can accept a suitable pure sample before trimming.

    Unsuitable samples keep prior geometry. During adaptive exploration,
    purity below ``minimum_purity_reset`` also triggers this rollback.
    Finite sampled evidence does not certify every design in the product.
    Retained optional arrays are ``None`` when disabled, not empty sentinels.
    """

    config = ComponentSsoOptions() if options is None else options
    _require_trimmer_budget(config.trimmer or trim_components, config.maximum_trimming_passes)
    generator = config.random_generator(rng)
    initial_state = copy.deepcopy(generator.bit_generator.state)
    if component_layout.dimension != design_space.dimension:
        raise ValueError("component layout and design space dimensions differ")
    regions, initial = _initial_component_regions(
        initial_design,
        design_space,
        component_layout,
        config,
    )
    records: list[ComponentIterationRecord] = []
    total_evaluations = 0
    model_budget = _ModelWorkBudget(config.model_work)
    model_work_exhausted = False
    trimming_stopped = False
    incomplete_trim_reason: SsoTerminationReason | None = None
    sampling_work = _SamplingWork(config.resources)
    rate = config.growth_rate
    exploration_iterations, consolidation_iterations = config.phase_iterations()
    previous_samples = np.empty((0, design_space.dimension), dtype=float)
    previous_labels: DesignLabels | None = None
    previous_purity = 1.0
    current_measure = float(np.prod(_component_measures(regions)))
    previous_grown_measure = current_measure
    previous_pre_growth_measure = current_measure
    termination_reason = SsoTerminationReason.NOT_RUN
    if (
        exploration_iterations + consolidation_iterations == 0
        and config.maximum_iterations > 0
        and config.maximum_function_evaluations is not None
        and (
            config.maximum_exploration_iterations is None
            or config.maximum_consolidation_iterations is None
        )
    ):
        termination_reason = SsoTerminationReason.EVALUATION_LIMIT
    last_trimming_data: (
        tuple[
            FloatArray,
            BoolArray,
            BoolArray,
            BoolArray,
            BoolArray,
            FloatArray,
        ]
        | None
    ) = None
    candidate_sampler = (
        sample_individual_feasible if config.candidate_sampler is None else config.candidate_sampler
    )
    native_candidate_sampler = inspect.unwrap(candidate_sampler)
    while isinstance(native_candidate_sampler, partial):
        native_candidate_sampler = inspect.unwrap(native_candidate_sampler.func)
    owns_candidate_limits = native_candidate_sampler is sample_individual_feasible
    candidate_proposal_limit = config.resources.maximum_proposal_rows
    candidate_padding_limit = None
    if owns_candidate_limits:
        bound_sampler = inspect.unwrap(candidate_sampler)
        while isinstance(bound_sampler, partial):
            bound_proposals = bound_sampler.keywords.get("maximum_evaluations")
            bound_padding = bound_sampler.keywords.get("maximum_padding")
            _validate_sampling_limits(0, bound_padding, 1, bound_proposals)
            if bound_proposals is not None:
                candidate_proposal_limit = min(candidate_proposal_limit, bound_proposals)
            if bound_padding is not None:
                candidate_padding_limit = (
                    bound_padding
                    if candidate_padding_limit is None
                    else min(candidate_padding_limit, bound_padding)
                )
            bound_sampler = inspect.unwrap(bound_sampler.func)
    padding_sampler = sample_box if config.padding_sampler is None else config.padding_sampler
    shape_sampler = (
        sample_component_shapes if config.shape_sampler is None else config.shape_sampler
    )

    for phase, maximum in (
        (OptimizationPhase.EXPLORATION, exploration_iterations),
        (OptimizationPhase.CONSOLIDATION, consolidation_iterations),
    ):
        if model_work_exhausted or trimming_stopped:
            break
        phase_evaluations = 0
        phase_cap = (
            config.maximum_exploration_evaluations
            if phase is OptimizationPhase.EXPLORATION
            else config.maximum_consolidation_evaluations
        )
        for iteration in range(maximum):
            prior_proposals = sampling_work.proposals
            prior_batches = sampling_work.batches
            start_total = perf_counter()
            adapt_time = 0.0
            grow_time = 0.0
            if phase is OptimizationPhase.EXPLORATION:
                if iteration > 0 and config.adaptive_growth:
                    start = perf_counter()
                    rate = _adapt_growth(
                        rate,
                        previous_purity,
                        previous_grown_measure,
                        previous_pre_growth_measure,
                        design_space.dimension,
                        config,
                    )
                    adapt_time = perf_counter() - start
                start = perf_counter()
                before_regions = tuple(region.expanded(rate) for region in regions)
                grow_time = perf_counter() - start
            else:
                before_regions = regions
            requested = config.sample_count(phase, iteration)
            config.resources.require_rows(requested, "maximum_sample_rows")
            config.resources.require_allocation(requested, design_space.dimension)
            if phase_cap is not None and phase_evaluations + requested > phase_cap:
                termination_reason = SsoTerminationReason.EVALUATION_LIMIT
                break
            if config.maximum_function_evaluations is not None:
                remaining = config.maximum_function_evaluations - total_evaluations
                if requested > remaining:
                    termination_reason = SsoTerminationReason.EVALUATION_LIMIT
                    break
            # Measure the grown regions before any model evaluation.
            # If their measure cannot be estimated, stop with the last accepted regions.
            try:
                before_measure = _component_measures(before_regions)
            except GeometryUnavailableError as error:
                termination_reason = (
                    SsoTerminationReason.WORK_LIMIT
                    if error.status == "work-limit"
                    else SsoTerminationReason.GEOMETRY_UNAVAILABLE
                )
                trimming_stopped = True
                break
            start = perf_counter()
            minimum_padding, maximum_padding = config.padding_limits(iteration)
            proposal_limit = min(sampling_work.remaining, candidate_proposal_limit)
            padding_limit = maximum_padding if config.use_padding else 0
            if candidate_padding_limit is not None:
                padding_limit = (
                    candidate_padding_limit
                    if padding_limit is None
                    else min(padding_limit, candidate_padding_limit)
                )
            if owns_candidate_limits and (
                requested * len(component_layout.indices) > proposal_limit
            ):
                termination_reason = SsoTerminationReason.WORK_LIMIT
                model_work_exhausted = True
                break
            retention_options = (
                {
                    "maximum_padding": padding_limit,
                    "maximum_evaluations": proposal_limit,
                }
                if owns_candidate_limits
                else {}
            )
            sampled: SamplingResult = candidate_sampler(
                before_regions,
                component_layout,
                requested,
                generator,
                **retention_options,
            )
            sampling_work.charge(sampled.attempted_count, sampled.batches)
            samples = _points(sampled.samples, design_space.dimension, "candidate_sampler samples")
            raw_padding = _points(
                sampled.padding_samples, design_space.dimension, "candidate_sampler padding_samples"
            )
            if samples.shape != (requested, design_space.dimension) or np.any(
                ~np.isfinite(samples)
            ):
                raise ValueError("candidate_sampler returned invalid evaluated samples")
            if (
                raw_padding.ndim != 2
                or raw_padding.shape[1] != design_space.dimension
                or np.any(~np.isfinite(raw_padding))
            ):
                raise ValueError("candidate_sampler returned invalid padding samples")
            if (
                np.any(samples < design_space.lower)
                or np.any(samples > design_space.upper)
                or np.any(raw_padding < design_space.lower)
                or np.any(raw_padding > design_space.upper)
            ):
                raise ValueError("candidate_sampler samples must lie within design_space")
            sampling_box_before = _combined_sampling_box(before_regions, component_layout)
            if any(
                not np.all(region.classify(samples[:, indices]).is_inside)
                for region, indices in zip(before_regions, component_layout.indices, strict=True)
            ):
                raise ValueError("candidate_sampler samples must lie inside candidate regions")
            if np.any(raw_padding < sampling_box_before.lower) or np.any(
                raw_padding > sampling_box_before.upper
            ):
                raise ValueError("candidate_sampler padding_samples must lie inside sampling_box")
            minimum_padding, maximum_padding = config.padding_limits(iteration)
            sampling_work.retained_rows = samples.shape[0]
            padding = _adjust_padding(
                raw_padding,
                sampling_box_before,
                minimum_padding,
                maximum_padding,
                padding_sampler,
                generator,
                sampling_work,
            )
            generate_time = perf_counter() - start
            start = perf_counter()
            try:
                evaluation_data = evaluate(evaluator, samples, _work_budget=model_budget)
            except ModelWorkLimitError:
                termination_reason = SsoTerminationReason.WORK_LIMIT
                model_work_exhausted = True
                break
            evaluate_time = perf_counter() - start
            total_evaluations += requested
            phase_evaluations += samples.shape[0]
            termination_reason = SsoTerminationReason.ITERATION_LIMIT
            start = perf_counter()
            labels = label_evaluation(
                evaluation_data,
                config.requirement_space,
                performance_scoring=config.performance_scoring,
                physical_scoring=config.physical_scoring,
            )
            label_time = perf_counter() - start
            start = perf_counter()
            purity = float(np.count_nonzero(labels.is_acceptable) / requested)
            acceptable_count = int(np.count_nonzero(labels.is_acceptable))
            useful_count = int(np.count_nonzero(labels.is_useful))
            joint_count = int(np.count_nonzero(labels.is_acceptable_and_useful))
            count_time = perf_counter() - start
            if config.allows_logging("debug"):
                _LOGGER.debug(
                    "component SSO %s iteration %d counts: samples=%d padding=%d "
                    "good=%d physically_feasible=%d acceptable=%d useful=%d joint=%d",
                    phase.value,
                    iteration + 1,
                    requested,
                    padding.shape[0],
                    int(np.count_nonzero(labels.is_good_performance)),
                    int(np.count_nonzero(labels.is_physically_feasible)),
                    acceptable_count,
                    useful_count,
                    joint_count,
                )
            rollback = phase is OptimizationPhase.EXPLORATION and (
                acceptable_count == 0
                or useful_count == 0
                or joint_count == 0
                or (config.adaptive_growth and purity < config.minimum_purity_reset)
            )
            invalid_sample = phase is OptimizationPhase.CONSOLIDATION and joint_count == 0
            if (rollback or invalid_sample) and config.allows_logging("warn"):
                _LOGGER.warning(
                    "component SSO %s iteration %d kept the prior regions because "
                    "the sample was unsuitable for trimming",
                    phase.value,
                    iteration + 1,
                )
            purity_satisfied = (
                phase is OptimizationPhase.CONSOLIDATION
                and purity >= config.consolidation_purity
                and not invalid_sample
            )
            shape_time = 0.0
            prepare_time = 0.0
            order_time = 0.0
            trim_time = 0.0
            leanness_time = 0.0
            start = perf_counter()
            after_regions = regions
            after_measure = _component_measures(regions)
            measure_time = perf_counter() - start
            trimming_diagnostics: tuple[CutDiagnostics, ...] = ()
            padding_used = np.empty((0, design_space.dimension), dtype=float)
            shape_samples = np.empty((0, design_space.dimension), dtype=float)
            trim = None
            performed_trim = not rollback and not invalid_sample and not purity_satisfied
            if performed_trim:
                prepared = _prepare_component_trim(
                    phase,
                    samples,
                    labels,
                    padding,
                    before_regions,
                    component_layout,
                    sampling_box_before,
                    config,
                    generator,
                    previous_samples,
                    previous_labels,
                    shape_sampler,
                    sampling_work,
                )
                trimming_samples = prepared.samples
                trimming_acceptable = prepared.acceptable
                trimming_useful = prepared.useful
                trimming_score = prepared.score
                trimming_padding = prepared.is_padding
                trimming_shape = prepared.is_shape
                padding_used = prepared.padding_used
                shape_samples = prepared.shape_samples
                shape_time = prepared.shape_seconds
                prepare_time = prepared.prepare_seconds
                start = perf_counter()
                try:
                    trim, order_time = _trim_with_options(
                        trimming_samples,
                        trimming_acceptable & trimming_useful,
                        trimming_acceptable,
                        trimming_score,
                        before_regions,
                        component_layout,
                        config,
                        generator,
                    )
                except GeometryUnavailableError as error:
                    # A trimmed region could not be measured. Keep the last accepted
                    # regions; the incomplete search then stops with a truthful reason.
                    trim, order_time = _unavailable_trim(regions, error.status), 0.0
                trim_time = max(perf_counter() - start - order_time, 0.0)
                after_regions, after_measure = trim.regions, trim.component_measure
                trimming_diagnostics = trim.diagnostics
                if (
                    config.apply_leanness is LeannessPolicy.ALWAYS
                    and trim.search_complete is not False
                ):
                    start = perf_counter()
                    is_remove = ~trimming_useful & ~trimming_padding
                    is_keep = trimming_acceptable & trimming_useful & ~trimming_padding
                    orderer = (
                        trimming_order
                        if config.trimming_orderer is None
                        else config.trimming_orderer
                    )
                    lean_order = orderer(
                        is_remove,
                        trimming_score,
                        mode=TrimmingOrderMode.LOW_TO_HIGH,
                        rng=generator,
                    )
                    lean_work = _TrimWork(
                        config.resources,
                        config.geometry_work,
                        config.save_trimming_diagnostics,
                        proposed=trim.candidates_proposed,
                        completed=trim.candidates_completed,
                        diagnostics_generated=trim.diagnostics_generated,
                    )
                    try:
                        lean_regions, lean_diagnostics = _component_leanness_pass(
                            trimming_samples,
                            is_keep,
                            lean_order,
                            component_layout,
                            after_regions,
                            collect_diagnostics=config.save_trimming_diagnostics,
                            maximum_diagnostics=max(
                                0,
                                config.resources.maximum_diagnostics - len(trimming_diagnostics),
                            ),
                            work=lean_work,
                        )
                        leanness_time = perf_counter() - start
                        start = perf_counter()
                        after_measure = _component_measures(lean_regions)
                        after_regions = lean_regions
                    except GeometryUnavailableError as error:
                        # Keep the measured trimmed regions when leaner regions cannot be measured.
                        lean_work.trimming_unavailable.append(
                            GeometryEvidence(None, False, error.status)
                        )
                        lean_diagnostics = ()
                        leanness_time = perf_counter() - start
                        start = perf_counter()
                    measure_time = perf_counter() - start
                    trimming_diagnostics += lean_diagnostics
                    trim = replace(
                        trim,
                        search_complete=(
                            False
                            if lean_work.exhausted or lean_work.trimming_unavailable
                            else trim.search_complete
                        ),
                        candidates_proposed=lean_work.proposed,
                        candidates_completed=lean_work.completed,
                        diagnostics_generated=lean_work.diagnostics_generated,
                        geometry_tie_evidence=trim.geometry_tie_evidence
                        + tuple(lean_work.geometry_ties),
                        trimming_geometry_evidence=trim.trimming_geometry_evidence
                        + tuple(lean_work.trimming_unavailable),
                    )
                last_trimming_data = (
                    trimming_samples,
                    trimming_acceptable,
                    trimming_useful,
                    trimming_padding,
                    trimming_shape,
                    trimming_score,
                )
                if trim.search_complete is False:
                    geometry_unavailable = incomplete_trim_reason is (
                        SsoTerminationReason.GEOMETRY_UNAVAILABLE
                    ) or any(
                        item.status != "work-limit" for item in trim.trimming_geometry_evidence
                    )
                    incomplete_trim_reason = (
                        SsoTerminationReason.GEOMETRY_UNAVAILABLE
                        if geometry_unavailable
                        else SsoTerminationReason.WORK_LIMIT
                    )
                if phase is OptimizationPhase.CONSOLIDATION and config.reuse_previous_samples:
                    previous_samples = prepared.considered_samples
                    previous_labels = prepared.considered_labels
            elif purity_satisfied and not invalid_sample:
                # This sample evaluates the retained candidate and remains valid
                # final leanness evidence even though no trimming was needed.
                empty_mask = np.zeros(samples.shape[0], dtype=bool)
                last_trimming_data = (
                    samples,
                    labels.is_acceptable,
                    labels.is_useful,
                    empty_mask,
                    empty_mask,
                    labels.score,
                )
            before_box = sampling_box_before
            after_box = _combined_sampling_box(after_regions, component_layout)
            start = perf_counter()
            geometry_evidence = (
                _component_geometry_evidence(regions, after_regions, config)
                if phase is OptimizationPhase.EXPLORATION
                and not config.fixed_exploration_iterations
                and performed_trim
                and (trim is None or trim.search_complete is not False)
                and purity >= config.exploration_purity
                else ()
            )
            converged = _component_converged(
                phase=phase,
                performed_trim=performed_trim
                and (trim is None or trim.search_complete is not False),
                prior_regions=regions,
                current_regions=after_regions,
                purity=purity,
                purity_satisfied=purity_satisfied,
                options=config,
                geometry_evidence=geometry_evidence,
            )
            convergence_time = perf_counter() - start
            records.append(
                _component_iteration_record(
                    phase=phase,
                    rate=rate if phase is OptimizationPhase.EXPLORATION else None,
                    requested=requested,
                    samples=samples,
                    evaluation_data=evaluation_data,
                    labels=labels,
                    acceptable_count=acceptable_count,
                    useful_count=useful_count,
                    joint_count=joint_count,
                    purity=purity,
                    before_measure=before_measure,
                    after_measure=after_measure,
                    padding=padding,
                    padding_used=padding_used,
                    shape_samples=shape_samples,
                    before_box=before_box,
                    after_box=after_box,
                    before_regions=before_regions,
                    after_regions=after_regions,
                    trimming_diagnostics=trimming_diagnostics,
                    timings=IterationTimings(
                        adapt_growth_rate=adapt_time,
                        grow=grow_time,
                        generate=generate_time,
                        evaluate=evaluate_time,
                        label=label_time,
                        count=count_time,
                        shape=shape_time,
                        prepare=prepare_time,
                        trimming_order=order_time,
                        trim=trim_time,
                        leanness=leanness_time,
                        measure=measure_time,
                        convergence=convergence_time,
                        total=perf_counter() - start_total,
                    ),
                    options=config,
                    trimming_result=trim,
                    geometry_evidence=geometry_evidence,
                    sampler_proposals=sampling_work.proposals - prior_proposals,
                    sampler_batches=sampling_work.batches - prior_batches,
                    reused_samples=(
                        prepared.considered_samples.shape[0] - samples.shape[0]
                        if performed_trim
                        else 0
                    ),
                )
            )
            if config.allows_logging("info"):
                _LOGGER.info(
                    "component SSO %s iteration %d: purity=%.6g measure=%.6g",
                    phase.value,
                    iteration + 1,
                    purity,
                    float(np.prod(after_measure)) if performed_trim else current_measure,
                )
            previous_purity = purity
            previous_pre_growth_measure = current_measure
            previous_grown_measure = float(np.prod(before_measure))
            if performed_trim:
                regions = after_regions
                current_measure = float(np.prod(after_measure))
                if phase is OptimizationPhase.EXPLORATION:
                    previous_samples = samples
                    previous_labels = labels
            if invalid_sample:
                termination_reason = SsoTerminationReason.INVALID_SAMPLE
                break
            if converged:
                termination_reason = SsoTerminationReason.CONVERGED
                break
    if (
        config.apply_leanness in (LeannessPolicy.ALWAYS, LeannessPolicy.END_ONLY)
        and last_trimming_data is not None
        and termination_reason
        not in (
            SsoTerminationReason.WORK_LIMIT,
            SsoTerminationReason.GEOMETRY_UNAVAILABLE,
        )
    ):
        samples, acceptable, useful, is_padding, _is_shape, score = last_trimming_data
        is_remove = ~useful & ~is_padding
        is_keep = acceptable & useful & ~is_padding
        orderer = trimming_order if config.trimming_orderer is None else config.trimming_orderer
        lean_order = orderer(
            is_remove,
            score,
            mode=TrimmingOrderMode.LOW_TO_HIGH,
            rng=generator,
        )
        last_record = records[-1]
        final_lean_work = _TrimWork(
            config.resources,
            config.geometry_work,
            config.save_trimming_diagnostics,
            proposed=last_record.trimming_candidates_proposed,
            completed=last_record.trimming_candidates_completed,
            diagnostics_generated=last_record.trimming_diagnostics_generated,
        )
        try:
            lean_regions, final_lean_diagnostics = _component_leanness_pass(
                samples,
                is_keep,
                lean_order,
                component_layout,
                regions,
                collect_diagnostics=config.save_trimming_diagnostics,
                maximum_diagnostics=max(
                    0, config.resources.maximum_diagnostics - len(last_record.trimming_diagnostics)
                ),
                work=final_lean_work,
            )
            _component_measures(lean_regions)
            regions = lean_regions
        except GeometryUnavailableError as error:
            # Keep the last measured regions when leaner regions cannot be measured.
            final_lean_work.trimming_unavailable.append(GeometryEvidence(None, False, error.status))
            final_lean_diagnostics = ()
        records[-1] = replace(
            last_record,
            trimming_candidates_proposed=final_lean_work.proposed,
            trimming_candidates_completed=final_lean_work.completed,
            trimming_diagnostics_generated=final_lean_work.diagnostics_generated,
            trimming_diagnostics=last_record.trimming_diagnostics + final_lean_diagnostics,
            geometry_tie_evidence=last_record.geometry_tie_evidence
            + tuple(final_lean_work.geometry_ties),
            trimming_geometry_evidence=last_record.trimming_geometry_evidence
            + tuple(final_lean_work.trimming_unavailable),
            trimming_search_complete=(
                False
                if final_lean_work.exhausted or final_lean_work.trimming_unavailable
                else last_record.trimming_search_complete
            ),
        )
        if any(item.status != "work-limit" for item in final_lean_work.trimming_unavailable):
            termination_reason = SsoTerminationReason.GEOMETRY_UNAVAILABLE
        elif final_lean_work.exhausted or final_lean_work.trimming_unavailable:
            termination_reason = SsoTerminationReason.WORK_LIMIT
    final_values: list[float | None] = []
    for final_region in regions:
        value = final_region.measure
        if value is None and not (
            isinstance(final_region, (PlanarRegion, CornerRemovalRegion)) and final_region.cuts
        ):
            value = final_region.sampling_box.measure
        final_values.append(value)
    final_components = (
        None
        if any(value is None for value in final_values)
        else np.asarray(final_values, dtype=float)
    )
    termination_reason = _reconcile_termination(
        termination_reason,
        config,
        total_evaluations,
        exploration_iterations,
        consolidation_iterations,
    )
    # An incomplete trim does not stop the search. If the run then reaches its
    # iteration limit, report the incomplete trim instead of that limit.
    if (
        incomplete_trim_reason is not None
        and termination_reason is SsoTerminationReason.ITERATION_LIMIT
    ):
        termination_reason = incomplete_trim_reason
    if (
        termination_reason is SsoTerminationReason.INVALID_SAMPLE
        and all(record.number_acceptable_designs == 0 for record in records)
        and config.allows_logging("warn")
    ):
        _LOGGER.warning(
            "component SSO found no acceptable sampled design in any iteration; "
            "check that the initial design satisfies the requirements"
        )
    return ComponentOptimizationResult(
        initial_design=initial,
        design_space=design_space,
        options=config,
        initial_rng_state=initial_state,
        model_work=model_budget.summary(),
        iterations=tuple(records),
        candidate_regions=tuple(regions),
        component_indices=component_layout.indices,
        termination_reason=termination_reason,
        final_component_measure=final_components,
        final_measure=None if final_components is None else float(np.prod(final_components)),
        final_geometry_evidence=tuple(
            geometry_change_evidence(region, region, policy=config.geometry_work)
            for region in regions
        ),
        trimming_geometry_evidence=tuple(
            evidence for record in records for evidence in record.trimming_geometry_evidence
        ),
    )


def postprocess_components(result: ComponentOptimizationResult) -> ComponentRunMetrics:
    """Convert a component optimization trace into aligned cumulative metrics.

    Parameters
    ----------
    result : ComponentOptimizationResult
        Completed optimization trace.

    Returns
    -------
    ComponentRunMetrics
        Per-iteration one-dimensional series plus component-measure matrices of
        shape ``(n_iterations, n_components)``.  Total measures are normalized
        by the design-space volume and component measures by the design-space
        volume of their own component.  ``cumulative_time`` and
        every ``time_elapsed_*`` series are in seconds; ``padding_ratio``,
        normalized measures, and change ratios are dimensionless.

    Notes
    -----
    Change ratios divide each iteration by its predecessor with a zero
    predecessor for the first iteration, so the leading entry is ``inf`` (or
    ``nan`` for a zero measure).
    """

    records = result.iterations
    evaluations = np.asarray([item.number_evaluated_samples for item in records], dtype=int)
    lengths = result.design_space.lengths
    full = float(np.prod(lengths))
    component_full = np.asarray(
        [
            float(np.prod(lengths[np.asarray(indices, dtype=int)]))
            for indices in result.component_indices
        ],
        dtype=float,
    )
    component_before = (
        np.stack([item.component_measure_before_trim for item in records], axis=0)
        if records
        else np.empty((0, len(result.component_indices)))
    )
    component_after = (
        np.stack([item.component_measure_after_trim for item in records], axis=0)
        if records
        else np.empty((0, len(result.component_indices)))
    )
    component_scale = np.where(component_full != 0.0, component_full, np.nan)
    generated_padding = np.asarray(
        [item.number_padding_samples_generated for item in records],
        dtype=int,
    )
    used_padding = np.asarray(
        [item.number_padding_samples_used for item in records],
        dtype=int,
    )
    padding_denominator = evaluations + used_padding
    return ComponentRunMetrics(
        **_common_metric_fields(records, full),
        final_measure=result.final_measure,
        generated_padding=generated_padding,
        used_padding=used_padding,
        padding_ratio=np.divide(
            used_padding,
            padding_denominator,
            out=np.zeros_like(used_padding, dtype=float),
            where=padding_denominator != 0,
        ),
        shape_samples=np.asarray(
            [item.number_shape_samples_used for item in records],
            dtype=int,
        ),
        component_measure_before_trim=component_before,
        component_measure_after_trim=component_after,
        normalized_component_measure_before_trim=component_before / component_scale,
        normalized_component_measure_after_trim=component_after / component_scale,
        ratio_component_measure_change_before_trim=_change_ratio(component_before),
        ratio_component_measure_change_after_trim=_change_ratio(component_after),
        time_elapsed_shape=_stage_times(records, "shape"),
        time_elapsed_prepare=_stage_times(records, "prepare"),
        time_elapsed_trimming_order=_stage_times(records, "trimming_order"),
        time_elapsed_leanness=_stage_times(records, "leanness"),
    )
