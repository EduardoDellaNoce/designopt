# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Prepare, run, and summarize component solution space optimization (SSO).

Exploration grows component regions before sampling. Consolidation samples their current geometry.
Evaluated labels guide trimming of the Cartesian product. Shape and padding rows support its
construction.
Retained records preserve selected arrays and timing data for later analysis.
The Cartesian product combines one local design from every component into a full design.
Shape rows define region boundaries. Padding rows supplement geometry construction without new model
evaluation.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import DesignEvaluation, DesignEvaluator
from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.core.geometry import Box

from ._component_regions import (
    ShapeSamplingControls,
    _combined_sampling_box,
    _component_measures,
    _initial_component_regions,
    _region_measure_estimate,
    _SamplerCounts,
    sample_component_shapes,
)
from ._component_trimming import (
    ComponentTrimmingControls,
    ComponentTrimResult,
    CutDiagnostics,
    _component_leanness_pass,
    _TrimWork,
    balanced_component_choice,
    preserve_viable_cut_cost,
    trim_components,
)
from ._iteration import _change_ratio, _common_metric_fields, _retained_fields, _stage_times
from ._sample_contracts import _points, _trim_inputs
from ._workflow_policy import (
    _classify_termination,
    _clip_growth_rate,
    _operation_summary,
    _primary_termination,
    _update_growth_rate,
    _validate_trimming_work,
)
from .box import (
    sample_box,
    trimming_order,
)
from .evaluation import evaluate, label_evaluation
from .geometry_policy import GeometryEvidence, GeometryUnavailableError
from .models import (
    ComponentFinalLeanness,
    ComponentIterationRecord,
    ComponentOptimizationResult,
    ComponentRunMetrics,
    ComponentSsoOptions,
    DesignLabels,
    FinalizationTimings,
    GrowthRateUpdate,
    IterationTimings,
    LeannessPolicy,
    OptimizationPhase,
    SsoTerminationReason,
)
from .regions import (
    CandidateRegion,
    ComponentLayout,
    ConvexHullRegion,
    CornerRemovalRegion,
    MeasureOptions,
    PlanarRegion,
    SamplingControls,
    SamplingLimitError,
    SamplingResult,
    sample_individual_feasible,
)
from .regions.geometry import geometry_change_evidence, geometry_is_subset

_LOGGER = logging.getLogger("designoptpy.sso.component")


def _adjust_padding(
    padding: FloatArray,
    sampling_box: Box,
    minimum: int,
    maximum: int | None,
    sampler: Callable[[Box, int, np.random.Generator], FloatArray],
    rng: np.random.Generator,
    counts: _SamplerCounts,
) -> FloatArray:
    """Trim padding to its maximum or extend it to its minimum.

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
    counts : _SamplerCounts
        Sampler-work totals of the complete operation. Supplements count complete rows.

    Returns
    -------
    FloatArray
        Retained padding with the requested minimum rows.

    Raises
    ------
    ValueError
        If padding limits conflict or the sampler returns invalid rows.
    """
    if maximum is not None and minimum > maximum:
        raise ValueError("minimum_padding must not exceed maximum_padding")
    adjusted = padding if maximum is None else padding[:maximum]
    missing = max(0, minimum - adjusted.shape[0])
    if missing:
        supplement = _points(
            sampler(sampling_box, missing, rng), sampling_box.dimension, "padding_sampler samples"
        )
        if supplement.shape[0] != missing:
            raise ValueError("padding_sampler returned invalid samples")
        if np.any(supplement < sampling_box.lower) or np.any(supplement > sampling_box.upper):
            raise ValueError("padding_sampler samples must lie inside sampling_box")
        counts.charge(missing, 1)
        adjusted = np.vstack((adjusted, supplement))
    return adjusted


_LABEL_FIELDS = (
    "score",
    "is_good_performance",
    "is_physically_feasible",
    "is_acceptable",
    "is_useful",
)


def _concatenate_labels(first: DesignLabels, second: DesignLabels) -> DesignLabels:
    """Concatenate two aligned label batches along their sample axis.

    Parameters
    ----------
    first, second : DesignLabels
        Label batches; ``first`` rows come first in the result.

    Returns
    -------
    DesignLabels
        Labels with ``n_first + n_second`` rows.
    """
    return DesignLabels(
        *(np.concatenate((getattr(first, name), getattr(second, name))) for name in _LABEL_FIELDS)
    )


def _reused_rows(
    samples: FloatArray,
    labels: DesignLabels,
    batch_samples: FloatArray,
    batch_labels: DesignLabels,
    maximum: int | None,
) -> tuple[FloatArray, DesignLabels]:
    """Return the rows that one consolidation iteration considers: reused rows, then its batch.

    The reused rows are ordered from old to new, because each iteration appends its batch. A
    cap keeps only the newest ``maximum`` reused rows before the batch is appended.

    Parameters
    ----------
    samples : FloatArray, shape (n_reused, n_variables)
        Earlier evaluated rows that consolidation reuses, oldest first.
    labels : DesignLabels
        Labels of ``samples``.
    batch_samples : FloatArray, shape (n_batch, n_variables)
        Evaluated rows of this iteration.
    batch_labels : DesignLabels
        Labels of ``batch_samples``.
    maximum : int or None
        Nonnegative cap on the reused rows (``ComponentSsoOptions.maximum_reused_samples``), or
        ``None`` for no cap.

    Returns
    -------
    tuple[FloatArray, DesignLabels]
        The kept reused rows followed by the batch rows, with their labels.
    """
    if maximum is not None and samples.shape[0] > maximum:
        start = samples.shape[0] - maximum
        samples = samples[start:]
        labels = DesignLabels(*(getattr(labels, name)[start:] for name in _LABEL_FIELDS))
    return np.vstack((samples, batch_samples)), _concatenate_labels(labels, batch_labels)


def _unavailable_trim(
    regions: Sequence[CandidateRegion], status: str, measure_options: MeasureOptions
) -> ComponentTrimResult:
    """Return an incomplete no-cut trim that keeps the last accepted component regions.

    This result applies when a trimmed region cannot be measured.
    The orchestrator then keeps regions that already have a measure and continues the run.
    ``status`` selects the incomplete-trim termination reason.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Last accepted component regions, each with a measure.
    status : str
        Geometry-evidence status that records why the trim is unavailable.
    measure_options : MeasureOptions
        Measure options of the run.

    Returns
    -------
    ComponentTrimResult
        The unchanged regions with ``passes_completed=0``, ``search_complete=False``, and
        ``stopped_at_pass_cap=False``.
    """
    return ComponentTrimResult(
        tuple(regions),
        _component_measures(regions, measure_options),
        (None,) * len(regions),
        passes_completed=0,
        search_complete=False,
        trimming_geometry_evidence=(GeometryEvidence(None, False, status),),
        stopped_at_pass_cap=False,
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
    *,
    measure_regions: bool = True,
) -> tuple[ComponentTrimResult, float]:
    """Invoke the configured or default component trimmer with one fixed call.

    Every trimmer receives the same keywords. ``controls`` carries the pass cap and the
    diagnostics retention choice from ``options``, and ``measure_regions``. A caller-supplied
    trimmer must return regions contained in the input regions. The function then recomputes
    the exclusion rows and counts and the viable counts of its result from the samples, so its
    diagnostics cannot overstate a trim.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_variables)
        Full designs considered by the trim.
    viable : BoolArray, shape (n_samples,)
        True for acceptable and useful samples that the trim keeps.
    acceptable : BoolArray, shape (n_samples,)
        True for acceptable samples; the others are ordered for removal.
    score : FloatArray, shape (n_samples,)
        Ranking score of the removal order.
    regions : Sequence[CandidateRegion]
        Current component regions.
    layout : ComponentLayout
        Coordinates of each component.
    options : ComponentSsoOptions
        Order, trimmer, strategies, pass cap, and geometry work policy.
    rng : numpy.random.Generator
        Generator of a random removal order.
    measure_regions : bool, default=True
        Whether the trimmer measures its regions (see
        ``ComponentTrimmingControls.measure_regions``). Only the built-in trimmer may skip
        them; a custom trimmer always measures.

    Returns
    -------
    result : ComponentTrimResult
        Trimmed regions, component measures, and cut diagnostics. The measures are NaN when
        ``measure_regions`` is false.
    order_seconds : float
        Wall-clock seconds spent computing the removal order, reported
        separately so callers can record the trimming-order stage.

    Raises
    ------
    ValueError
        If the trimmer result has the wrong type, invalid measures, a changed domain, a region
        outside the input region, or invalid work evidence.
    """
    orderer = trimming_order if options.trimming_orderer is None else options.trimming_orderer
    trimmer: Callable[..., ComponentTrimResult] = (
        trim_components if options.trimmer is None else options.trimmer
    )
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
        controls=ComponentTrimmingControls(
            maximum_passes=options.maximum_trimming_passes,
            retain_diagnostics=options.save_trimming_diagnostics,
            measure_regions=measure_regions or options.trimmer is not None,
            measure_options=options.measure_options,
        ),
    )
    _validate_trimming_work(result, options.maximum_trimming_passes)
    if not isinstance(result, ComponentTrimResult) or len(result.regions) != len(regions):
        raise ValueError("trimmer must return a ComponentTrimResult with one region per component")
    values = np.asarray(result.component_measure)
    measured = measure_regions or options.trimmer is not None
    if values.shape != (len(regions),) or (
        measured and (np.iscomplexobj(values) or np.any(~np.isfinite(values)) or np.any(values < 0))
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
        requested_rows = np.unique(order).astype(np.int64)
        residual_rows = requested_rows[inside[requested_rows]]
        result = replace(
            result,
            residual_exclusions=int(residual_rows.size),
            residual_exclusion_indices=residual_rows,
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
    growth_rate_update: GrowthRateUpdate | None = None,
    growth_rate_after_rollback: float | None = None,
    leanness_work: _TrimWork | None = None,
) -> ComponentIterationRecord:
    """Build one retained component trace record from an executed iteration.

    The total measures before and after trimming are the products of the component measures.
    Optional arrays and regions are retained only when their ``save_...`` option is True.
    A consolidation batch that meets ``consolidation_purity`` runs no trim, but it can run
    iteration leanness; ``leanness_work`` then supplies the candidate counts and any
    unavailable leanness geometry.

    Parameters
    ----------
    phase : OptimizationPhase
        Phase of the iteration.
    rate : float | None
        Growth rate used, or ``None`` when no growth step ran.
    requested : int
        Number of evaluated samples.
    samples, evaluation_data, labels
        Evaluated designs, their deficits, and their labels.
    acceptable_count, useful_count, joint_count : int
        Acceptable, useful, and acceptable-and-useful sample counts.
    purity : float
        Acceptable share of the evaluated samples, in ``[0, 1]``.
    before_measure, after_measure : FloatArray, shape (n_components,)
        Component measures before and after trimming.
    padding, padding_used : FloatArray
        Generated padding rows and the rows used by the trim.
    shape_samples : FloatArray
        Shape rows used by the trim.
    before_box, after_box : Box
        Sampling boxes before and after trimming.
    before_regions, after_regions : tuple[CandidateRegion, ...]
        Component regions before and after trimming.
    trimming_diagnostics : tuple[CutDiagnostics, ...]
        Per-cut diagnostics of the trim.
    timings : IterationTimings
        Elapsed seconds of the iteration steps.
    options : ComponentSsoOptions
        Run options with the retention flags.
    trimming_result : ComponentTrimResult | None, optional
        Trim result, or ``None`` when no trim ran.
    sampler_proposals, sampler_batches : int, optional
        Sampler work of the iteration.
    reused_samples : int, optional
        Number of previous-iteration rows reused by the trim.
    geometry_evidence : tuple[GeometryEvidence, ...], optional
        Geometry-comparison evidence of the convergence check.
    growth_rate_update : GrowthRateUpdate | None, optional
        Outcome of the exploration growth-rate update, or ``None`` in consolidation.
    growth_rate_after_rollback : float | None, optional
        Reduced rate after an adaptive rollback, or ``None``.
    leanness_work : _TrimWork | None, optional
        Work of the iteration leanness, or ``None`` when no leanness ran. Its
        ``rank_deficient_trials`` gives ``leanness_rank_deficient_trials``, and its leanness
        shortcut and update counts give the ``leanness_*`` counts. Its candidate counts
        and unavailable geometry are used only when ``trimming_result`` is ``None``, because a
        trim result already holds them. Unavailable leanness geometry then reports
        ``trimming_search_complete=False``.

    Returns
    -------
    ComponentIterationRecord
        Read-only record of the iteration.
    """

    if trimming_result is None and leanness_work is not None:
        # A pure consolidation batch: only iteration leanness searched for cuts.
        lean_unavailable = tuple(leanness_work.trimming_unavailable)
        search_complete: bool | None = False if lean_unavailable else None
        geometry_unavailable: tuple[GeometryEvidence, ...] = lean_unavailable
        candidates = (
            leanness_work.proposed,
            leanness_work.completed,
            leanness_work.diagnostics_generated,
        )
    else:
        search_complete = trimming_result.search_complete if trimming_result else None
        geometry_unavailable = trimming_result.trimming_geometry_evidence if trimming_result else ()
        candidates = (
            (
                trimming_result.candidates_proposed,
                trimming_result.candidates_completed,
                trimming_result.diagnostics_generated,
            )
            if trimming_result
            else (0, 0, 0)
        )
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
        sampling_box_before_trim=(before_box if options.save_sampling_box_before_trim else None),
        sampling_box_after_trim=(after_box if options.save_sampling_box_after_trim else None),
        candidate_regions_before_trim=(
            before_regions if options.save_candidate_regions_before_trim else None
        ),
        candidate_regions_after_trim=(
            after_regions if options.save_candidate_regions_after_trim else None
        ),
        trimming_diagnostics=(trimming_diagnostics if options.save_trimming_diagnostics else ()),
        number_padding_samples_generated=padding.shape[0],
        number_padding_samples_used=padding_used.shape[0],
        number_shape_samples_used=shape_samples.shape[0],
        trimming_search_complete=search_complete,
        geometry_evidence=geometry_evidence,
        trimming_geometry_evidence=geometry_unavailable,
        trimming_passes_completed=(trimming_result.passes_completed if trimming_result else None),
        residual_exclusions=(trimming_result.residual_exclusions if trimming_result else None),
        residual_exclusion_indices=(
            trimming_result.residual_exclusion_indices if trimming_result else None
        ),
        sampler_proposals=sampler_proposals,
        sampler_batches=sampler_batches,
        number_reused_samples=reused_samples,
        trimming_candidates_proposed=candidates[0],
        trimming_candidates_completed=candidates[1],
        trimming_diagnostics_generated=candidates[2],
        trimming_shortcut_trials=trimming_result.shortcut_trials if trimming_result else 0,
        trimming_rank_deficient_trials=(
            trimming_result.rank_deficient_trials if trimming_result else 0
        ),
        leanness_rank_deficient_trials=(
            leanness_work.rank_deficient_trials if leanness_work else 0
        ),
        leanness_shortcut_trials=(leanness_work.leanness_shortcut_trials if leanness_work else 0),
        leanness_combined_updates=(leanness_work.combined_updates if leanness_work else None),
        leanness_per_removal_updates=(leanness_work.per_removal_updates if leanness_work else None),
        leanness_combined_update_fallbacks=(
            leanness_work.combined_update_fallbacks if leanness_work else None
        ),
        trimming_timings=trimming_result.timings if trimming_result else None,
        growth_rate_update=growth_rate_update,
        growth_rate_after_rollback=growth_rate_after_rollback,
    )


@dataclass(frozen=True, slots=True)
class _PreparedComponentTrim:
    """Aligned sample groups and timings prepared for component trimming.

    ``shape_seconds`` is ``None`` when the phase uses no shape samples, so the shape sampler
    did not run. ``prepare_seconds`` is always measured.
    """

    samples: FloatArray
    acceptable: BoolArray
    useful: BoolArray
    score: FloatArray
    is_padding: BoolArray
    padding_used: FloatArray
    shape_samples: FloatArray
    considered_samples: FloatArray
    considered_labels: DesignLabels
    shape_seconds: float | None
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
    shape_sampler: Callable[..., SamplingResult],
    shape_controls: ShapeSamplingControls,
    sampler_counts: _SamplerCounts,
) -> _PreparedComponentTrim:
    """Combine current, reused, shape, and padding samples for one trim pass.

    Every shape sampler receives ``shape_controls`` and returns a ``SamplingResult``.
    Its reported proposals and batches are added to ``sampler_counts``.

    Shape and padding rows are not evaluated by the model, so they receive fixed labels.
    A shape row is acceptable, has score zero, and is useful when the phase option
    ``shape_samples_useful_...`` is True. A padding row is acceptable, not useful, and has
    score -1. Both kinds are marked in ``is_padding``.

    Parameters
    ----------
    phase : OptimizationPhase
        Current phase; it selects the shape and reuse options.
    samples : FloatArray, shape (n_samples, n_variables)
        Evaluated samples of this iteration.
    labels : DesignLabels
        Labels of ``samples``.
    padding : FloatArray
        Padding rows of this iteration.
    before_regions : tuple[CandidateRegion, ...]
        Component regions before trimming.
    layout : ComponentLayout
        Coordinates of each component.
    sampling_box : Box
        Box that every shape row must lie in.
    options : ComponentSsoOptions
        Shape, padding, and reuse options.
    rng : numpy.random.Generator
        Generator of the shape sampler.
    previous_samples : FloatArray
        Earlier evaluated rows that consolidation reuses, oldest first (see
        ``ComponentSsoOptions.reuse_previous_samples`` and ``maximum_reused_samples``).
    previous_labels : DesignLabels | None
        Labels of ``previous_samples``, or ``None`` without a previous iteration.
    shape_sampler : callable
        Shape sampler that returns a ``SamplingResult``.
    shape_controls : ShapeSamplingControls
        Work controls passed to the shape sampler.
    sampler_counts : _SamplerCounts
        Run sampler-work totals; updated in place.

    Returns
    -------
    _PreparedComponentTrim
        Aligned trimming rows, labels, scores, and padding mask, and the timing of the shape
        and preparation steps.

    Raises
    ------
    ValueError
        If the shape sampler returns padding rows or rows outside ``sampling_box``.
    """

    considered_samples = samples
    considered_labels = labels
    if (
        phase is OptimizationPhase.CONSOLIDATION
        and options.reuse_previous_samples
        and previous_labels is not None
    ):
        considered_samples, considered_labels = _reused_rows(
            previous_samples, previous_labels, samples, labels, options.maximum_reused_samples
        )
    shape_samples = np.empty((0, samples.shape[1]), dtype=float)
    shape_seconds: float | None = None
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
        shaped = shape_sampler(
            before_regions,
            layout,
            sampling_box,
            shape_type,
            rng,
            controls=shape_controls,
        )
        sampler_counts.charge(shaped.attempted_count, shaped.batches)
        shape_samples = _points(shaped.samples, samples.shape[1], "shape_sampler samples")
        if np.asarray(shaped.padding_samples).size:
            raise ValueError("shape_sampler must return no padding samples")
        if np.any(shape_samples < sampling_box.lower) or np.any(shape_samples > sampling_box.upper):
            raise ValueError("shape_sampler samples must lie inside sampling_box")
        shape_seconds = perf_counter() - start
    start = perf_counter()
    trimming_samples = considered_samples
    trimming_acceptable = considered_labels.is_acceptable.copy()
    trimming_useful = considered_labels.is_useful.copy()
    trimming_score = considered_labels.score.copy()
    trimming_padding = np.zeros(considered_samples.shape[0], dtype=bool)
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
    return _PreparedComponentTrim(
        trimming_samples,
        trimming_acceptable,
        trimming_useful,
        trimming_score,
        trimming_padding,
        padding_used,
        shape_samples,
        considered_samples,
        considered_labels,
        shape_seconds,
        perf_counter() - start,
    )


def _apply_component_leanness(
    samples: FloatArray,
    acceptable: BoolArray,
    useful: BoolArray,
    is_padding: BoolArray,
    score: FloatArray,
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    options: ComponentSsoOptions,
    rng: np.random.Generator,
    work: _TrimWork,
) -> tuple[tuple[CandidateRegion, ...], FloatArray | None, tuple[CutDiagnostics, ...], float]:
    """Remove region geometry that no kept evaluated design supports.

    Leanness is one pass of component trimming with a different purpose. It removes the
    evaluated rows that are not useful, in the order ``options.leanness_order`` (ascending
    score by default), and it protects every evaluated row that is both acceptable and useful.
    It uses evaluated rows only: padding and shape rows do not enter, so they cannot change a
    cut. The per-iteration pass (``LeannessPolicy.ALWAYS``) and the final pass (``ALWAYS`` or
    ``END_ONLY``) both use this function, so both follow one rule.

    Parameters
    ----------
    samples : FloatArray
        Full-design trimming rows of one iteration, with one design per row.
    acceptable, useful, is_padding : BoolArray
        One label per row: acceptable, useful, and generated padding or shape row.
    score : FloatArray
        Ranking score of each row; finite, or ``+inf`` for a model-rejected row.
    regions : sequence of CandidateRegion
        Component regions to make lean, in layout order.
    layout : ComponentLayout
        Mapping from components to full-design coordinate columns.
    options : ComponentSsoOptions
        Supplies ``leanness_orderer`` and ``leanness_order``, the diagnostics retention choice,
        ``defer_leanness_updates``, and ``fast_leanness_diagnostics``.
    rng : numpy.random.Generator
        Generator passed to the removal orderer.
    work : _TrimWork
        Candidate-work counters. Unavailable geometry is appended to
        ``work.trimming_unavailable``. A rejected rank-deficient hull trial adds one to
        ``work.rank_deficient_trials`` instead.

    Returns
    -------
    regions : tuple of CandidateRegion
        The leaner regions. When the leaner regions cannot be built or measured, the
        input regions, which keep their own measures.
    measures : FloatArray or None
        Component measures of the leaner regions, or ``None`` when the input regions are
        returned.
    diagnostics : tuple of CutDiagnostics
        Applied leanness cuts when ``options.save_trimming_diagnostics`` is true.
    measure_seconds : float
        Wall-clock seconds spent measuring the leaner regions.
    """
    evaluated = ~is_padding
    samples = samples[evaluated]
    is_remove = ~useful[evaluated]
    is_keep = acceptable[evaluated] & useful[evaluated]
    orderer = trimming_order if options.leanness_orderer is None else options.leanness_orderer
    lean_order = orderer(is_remove, score[evaluated], mode=options.leanness_order, rng=rng)
    measure_start: float | None = None
    try:
        lean_regions, diagnostics = _component_leanness_pass(
            samples,
            is_keep,
            lean_order,
            layout,
            regions,
            collect_diagnostics=options.save_trimming_diagnostics,
            work=work,
            defer_updates=options.defer_leanness_updates,
            fast_diagnostics=options.fast_leanness_diagnostics,
            measure_options=options.measure_options,
        )
        measure_start = perf_counter()
        measures = _component_measures(lean_regions, options.measure_options)
    except GeometryUnavailableError as error:
        # Keep the measured input regions when leaner regions are unavailable.
        work.trimming_unavailable.append(GeometryEvidence(None, False, error.status))
        measure_seconds = 0.0 if measure_start is None else perf_counter() - measure_start
        return tuple(regions), None, (), measure_seconds
    return lean_regions, measures, diagnostics, perf_counter() - measure_start


def _custom_geometry_evidence(
    options: ComponentSsoOptions,
    prior: tuple[CandidateRegion, ...],
    current: tuple[CandidateRegion, ...],
) -> tuple[GeometryEvidence, ...]:
    """Return the evidence of the custom component geometry-change metric.

    Parameters
    ----------
    options : ComponentSsoOptions
        Options with a callable ``geometry_change``.
    prior, current : tuple of CandidateRegion
        Accepted regions before and after one batch.

    Returns
    -------
    tuple[GeometryEvidence, ...]
        One complete record with the finite nonnegative change of the whole product.

    Raises
    ------
    ValueError
        If the metric does not return a finite nonnegative real scalar.
    """
    assert options.geometry_change is not None
    raw = np.asarray(options.geometry_change(prior, current))
    if raw.ndim != 0 or raw.dtype.kind not in "iuf" or not np.isfinite(raw) or float(raw) < 0:
        raise ValueError("geometry_change must return a finite nonnegative real scalar")
    return (GeometryEvidence(float(raw), True, "complete"),)


def _component_converged(
    *,
    phase: OptimizationPhase,
    performed_trim: bool,
    purity: float,
    purity_satisfied: bool,
    options: ComponentSsoOptions,
    geometry_evidence: Sequence[GeometryEvidence],
) -> bool:
    """Return whether the active optimization phase has converged.

    Purity is the fraction of evaluated designs labeled acceptable.
    Exploration grows candidate regions; consolidation refines them without growth.

    Parameters
    ----------
    phase : OptimizationPhase
        Phase of the current iteration.
    performed_trim : bool
        Whether the iteration completed a trimming search.
    purity : float
        Sampled acceptable fraction of the iteration, in ``[0, 1]``.
    purity_satisfied : bool
        Whether a consolidation sample met ``consolidation_purity`` before trimming.
    options : ComponentSsoOptions
        Supplies the fixed-iteration switches, the purity threshold, and the geometry
        tolerance.
    geometry_evidence : sequence of GeometryEvidence
        One prior-to-current comparison per component, or one record of a custom metric. The
        caller computes it only when an exploration iteration can converge.

    Returns
    -------
    bool
        Exploration converges after a completed trim, with purity at least
        ``exploration_purity``, when every component comparison is complete and changes by at
        most ``exploration_geometry_tolerance``. An unavailable comparison cannot certify
        convergence. Consolidation converges when its sample met ``consolidation_purity``.
        Fixed-iteration switches disable both rules.
    """
    if phase is OptimizationPhase.EXPLORATION:
        if (
            options.fixed_exploration_iterations
            or not performed_trim
            or purity < options.exploration_purity
        ):
            return False
        # Without a comparison, no evidence can certify a small change.
        return bool(geometry_evidence) and all(
            item.complete
            and item.change is not None
            and item.change <= options.exploration_geometry_tolerance
            for item in geometry_evidence
        )
    return not options.fixed_consolidation_iterations and purity_satisfied


def optimize_components(
    evaluator: DesignEvaluator | Callable[[FloatArray], object],
    initial_design: Box | ArrayLike | Sequence[CandidateRegion],
    design_space: Box,
    component_layout: ComponentLayout,
    *,
    options: ComponentSsoOptions | None = None,
    rng: np.random.Generator | int | None = None,
) -> ComponentOptimizationResult:
    """Approximate a Cartesian component solution space by stochastic optimization.

    Solution space optimization (SSO) estimates a set of acceptable designs.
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
    rng : numpy.random.Generator | int | None
        Random number generator (RNG) of the run, converted once by
        ``numpy.random.default_rng``. A Generator is used directly and advances. An integer seed
        creates a new generator, so equal seeds reproduce the run. None draws fresh
        operating-system entropy. The options hold no random state; this keyword is the only
        source of randomness.

    Returns
    -------
    ComponentOptimizationResult
        Final candidate-region tuple, component indices, initial random number generator (RNG)
        state, requested and effective options, the optional evaluator snapshot, and
        chronological iteration records.

    Raises
    ------
    ValueError
        If the layout, design space, and initial design or regions disagree. Also if a
        configured strategy (candidate or shape sampler, trimmer, trimming order, growth
        adaptation, or region factory) returns a result that breaks its documented contract.
        Also, before any sampling, if a numeric initial design has a zero-width interval, such
        as a point seed, while ``growth_rate`` is zero and exploration has iterations. The
        first growth cannot give that interval a width, so exploration cannot start.

    Notes
    -----
    Exploration expands regions; consolidation samples without growth. Shape
    points and optionally reused prior samples supplement candidate samples.
    Both phases default to fixed iteration counts, subject to other stopping
    conditions and evaluation caps. A phase admits a scheduled batch only when the whole
    batch fits every remaining evaluation cap; otherwise that phase stops. Disable a phase's
    fixed switch to permit its convergence criterion. Exploration needs a completed trim,
    sufficient purity, and complete small geometry comparisons for every component, or a small
    ``ComponentSsoOptions.geometry_change`` value. A numeric seed cannot converge in its first
    accepted batch: it is not evidence for a solution space, so the first accepted regions have
    no earlier regions to compare. A supplied region sequence can converge at once.
    Consolidation can accept a suitable pure sample before trimming. Such a batch skips
    ordinary trimming, but iteration leanness still applies under ``LeannessPolicy.ALWAYS``,
    and its rows (with reused rows) stay evidence for reuse and final leanness.

    Unsuitable samples keep prior geometry. During adaptive exploration,
    purity below ``minimum_purity_reset`` also triggers this rollback.
    Each exploration batch then updates the growth rate once. A rollback reduces it. An
    accepted batch adapts it from purity and the products of the component measures of the
    grown and accepted regions (see :class:`~designoptpy.sso.GrowthRateUpdate`).
    After final leanness, the run checks that every returned region still contains an
    acceptable and useful evaluated row of the latest accepted evidence. A run that evaluated
    a batch and keeps no such witness reports ``no-valid-sample``.
    Finite sampled evidence does not certify every design in the product.
    Retained optional arrays are ``None`` when disabled, not empty sentinels.

    A work budget ends the run with ``work-limit``. The run keeps the last accepted regions
    and the records of the completed iterations. Two events end the run this way. One is the
    candidate-sampler proposal cap before a sampler call. The other is a rejection sampler
    that raises :class:`~designoptpy.sso.regions.SamplingLimitError` while it draws candidate
    rows or completes shape rows. An iteration that such a stop interrupts has no record.
    Its sampler proposals still count in ``sampler_proposals``. The configured final
    leanness applies after every stop reason.

    The result keeps every triggered stopping reason in ``termination_reasons``, in the
    :class:`~designoptpy.sso.SsoTerminationReason` priority, and ``termination_reason`` is the
    first one. ``geometry-incomplete`` is appended, and it replaces only a bare
    ``iteration-limit`` as the status. A run that a cap or a work limit stops before its first
    evaluation reports ``not-run`` with the stopping cause second.
    """

    config = ComponentSsoOptions() if options is None else options
    generator = np.random.default_rng(rng)
    initial_state = copy.deepcopy(generator.bit_generator.state)
    if component_layout.dimension != design_space.dimension:
        raise ValueError("component layout and design space dimensions differ")
    # The run time includes the construction of the initial regions.
    run_start = perf_counter()
    regions, initial = _initial_component_regions(
        initial_design,
        design_space,
        component_layout,
        config,
    )
    records: list[ComponentIterationRecord] = []
    total_evaluations = 0
    # Evaluated rows of each phase, and which evaluation cap refused a scheduled batch.
    phase_evaluations = {OptimizationPhase.EXPLORATION: 0, OptimizationPhase.CONSOLIDATION: 0}
    total_cap_refused = False
    phase_cap_refused = {
        OptimizationPhase.EXPLORATION: False,
        OptimizationPhase.CONSOLIDATION: False,
    }
    # Facts of the operation summary that the termination reasons do not keep: the evaluated
    # batches of each phase, the joint count of the latest evaluated batch, an early stop of
    # consolidation, and a trimming search that stopped at a work limit.
    phase_batches = {OptimizationPhase.EXPLORATION: 0, OptimizationPhase.CONSOLIDATION: 0}
    last_joint_count: int | None = None
    consolidation_converged = False
    trimming_search_incomplete = False
    # Stopping facts of the run. The status is classified from them after the loops, in the
    # SsoTerminationReason priority (_classify_termination). work_stop_reason is set when a work
    # budget or unavailable grown geometry ends the run early, or when final leanness is
    # unavailable.
    work_stop_reason: SsoTerminationReason | None = None
    incomplete_trim_reason: SsoTerminationReason | None = None
    exploration_converged = False
    # Keep the latest attempted convergence comparison. Diagnostic-only comparisons and
    # fixed iteration runs do not supply a failed convergence certificate.
    geometry_incomplete = False
    # A numeric seed defines no earlier regions to compare. The first accepted batch does.
    regions_defined = not isinstance(initial, Box)
    # Purity of the last evaluated consolidation batch met consolidation_purity.
    consolidation_purity_satisfied = False
    invalid_sample_stopped_run = False
    sampler_counts = _SamplerCounts()
    # With adaptive growth, every executed rate lies inside its bounds, also the first one.
    rate = (
        _clip_growth_rate(config.growth_rate, config)
        if config.adaptive_growth
        else config.growth_rate
    )
    # Iteration limits come only from the iteration options; evaluation caps only cap.
    exploration_iterations, consolidation_iterations = config.phase_iterations()
    # A seed region is exactly its seed box. Zero growth keeps a zero-width interval flat, so
    # every sample and trim would describe a set of measure zero.
    if (
        isinstance(initial, Box)
        and rate == 0
        and exploration_iterations > 0
        and np.any(initial.lengths == 0)
    ):
        raise ValueError(
            "a numeric initial design with a zero-width interval needs a positive growth_rate; "
            "zero growth keeps the seed flat, so exploration cannot start"
        )
    # The run record states the executed options next to the requested ones.
    effective_options = config.effective_options()
    # The snapshot records evaluator values before the first batch, also when no batch runs.
    evaluator_snapshot = (
        None if config.evaluator_snapshot is None else config.evaluator_snapshot(evaluator)
    )
    previous_samples = np.empty((0, design_space.dimension), dtype=float)
    previous_labels: DesignLabels | None = None
    # Measures of the accepted component regions, and their product: the previous size of the
    # growth update. A rolled-back batch keeps these regions and reuses their measures.
    accepted_measures = _component_measures(regions, config.measure_options)
    current_measure = float(np.prod(accepted_measures))
    # Rows, acceptable, useful, and padding labels, and scores of the latest accepted
    # evidence: the evidence of final leanness and of the witness check.
    last_trimming_data: tuple[FloatArray, BoolArray, BoolArray, BoolArray, FloatArray] | None = None
    candidate_sampler = (
        sample_individual_feasible if config.candidate_sampler is None else config.candidate_sampler
    )
    padding_sampler = sample_box if config.padding_sampler is None else config.padding_sampler
    shape_sampler = (
        sample_component_shapes if config.shape_sampler is None else config.shape_sampler
    )
    # Every shape sampler receives the same controls. Shape completion samples
    # complements with the candidate sampler, its proposal cap, and no padding.
    shape_controls = ShapeSamplingControls(
        candidate_sampler=candidate_sampler,
        candidate_controls=SamplingControls(
            maximum_evaluations=config.maximum_sampler_evaluations, maximum_padding=0
        ),
    )
    # Iteration leanness replaces the measures of every available trim result, so the built-in
    # trimmer skips them. A retained trimming history keeps the measured trim, as before.
    trim_measures_regions = not (
        config.trimmer is None
        and config.apply_leanness is LeannessPolicy.ALWAYS
        and not config.save_trimming_diagnostics
    )

    for phase, maximum in (
        (OptimizationPhase.EXPLORATION, exploration_iterations),
        (OptimizationPhase.CONSOLIDATION, consolidation_iterations),
    ):
        if work_stop_reason is not None:
            break
        phase_cap = (
            config.maximum_exploration_evaluations
            if phase is OptimizationPhase.EXPLORATION
            else config.maximum_consolidation_evaluations
        )
        for iteration in range(maximum):
            prior_proposals = sampler_counts.proposals
            prior_batches = sampler_counts.batches
            start_total = perf_counter()
            # Whole-batch admission: a phase admits its scheduled batch only when the whole
            # batch fits every remaining evaluation cap. A truncated batch could accept grown
            # regions from very few rows, so the phase stops instead.
            requested = config.sample_count(phase, iteration)
            phase_refusal = (
                phase_cap is not None and phase_evaluations[phase] + requested > phase_cap
            )
            total_refusal = (
                config.maximum_function_evaluations is not None
                and total_evaluations + requested > config.maximum_function_evaluations
            )
            if phase_refusal or total_refusal:
                # Record which cap refused the batch; the classification names it.
                total_cap_refused = total_cap_refused or total_refusal
                phase_cap_refused[phase] = phase_refusal
                break
            # A stage that does not run keeps None, so its time is not read as a measured zero.
            adapt_time: float | None = None
            grow_time: float | None = None
            if phase is OptimizationPhase.EXPLORATION:
                start = perf_counter()
                # A grown region can be unavailable, for example when a hull refit fails its
                # consistency check. Stop with the last accepted regions, as for a grown
                # measure that cannot be estimated below.
                try:
                    before_regions = tuple(region.expanded(rate) for region in regions)
                except GeometryUnavailableError as error:
                    work_stop_reason = (
                        SsoTerminationReason.WORK_LIMIT
                        if error.status == "work-limit"
                        else SsoTerminationReason.GEOMETRY_UNAVAILABLE
                    )
                    break
            else:
                before_regions = regions
            # Measure the grown regions before any model evaluation.
            # If their measure cannot be estimated, stop with the last accepted regions.
            measure_start = perf_counter()
            try:
                before_measure = _component_measures(before_regions, config.measure_options)
            except GeometryUnavailableError as error:
                work_stop_reason = (
                    SsoTerminationReason.WORK_LIMIT
                    if error.status == "work-limit"
                    else SsoTerminationReason.GEOMETRY_UNAVAILABLE
                )
                break
            # Component growth includes the measurement of the grown regions. A consolidation
            # batch does not grow, so this is its pre-trim measure.
            pre_trim_measure_time: float | None = None
            if phase is OptimizationPhase.EXPLORATION:
                grow_time = perf_counter() - start
            else:
                pre_trim_measure_time = perf_counter() - measure_start
            start = perf_counter()
            minimum_padding, maximum_padding = config.padding_limits(iteration)
            sampler_controls = SamplingControls(
                maximum_evaluations=config.maximum_sampler_evaluations,
                maximum_padding=maximum_padding if config.use_padding else 0,
            )
            # One proposal is one component-region membership test. Each accepted design
            # passed one test per component, so `requested * n_components` proposals is
            # the least work that can fill the sample. The pre-check applies to every
            # candidate sampler, however it is wrapped, and spends no proposal.
            if (
                sampler_controls.maximum_evaluations is not None
                and requested * len(component_layout.indices) > sampler_controls.maximum_evaluations
            ):
                work_stop_reason = SsoTerminationReason.WORK_LIMIT
                break
            try:
                sampled: SamplingResult = candidate_sampler(
                    before_regions,
                    component_layout,
                    requested,
                    generator,
                    controls=sampler_controls,
                )
            except SamplingLimitError as error:
                # The sampler used its proposal or batch budget before it filled the sample.
                # Charge the attempted work and stop with the last accepted regions.
                sampler_counts.charge(error.attempted_count, error.batches)
                work_stop_reason = SsoTerminationReason.WORK_LIMIT
                if config.allows_logging(logging.WARNING):
                    _LOGGER.warning(
                        "component SSO %s iteration %d stopped at a sampling limit: %s",
                        phase.value,
                        iteration + 1,
                        error,
                    )
                break
            sampler_counts.charge(sampled.attempted_count, sampled.batches)
            samples = _points(sampled.samples, design_space.dimension, "candidate_sampler samples")
            raw_padding = _points(
                sampled.padding_samples, design_space.dimension, "candidate_sampler padding_samples"
            )
            if samples.shape[0] != requested:
                raise ValueError("candidate_sampler returned invalid evaluated samples")
            if (
                np.any(samples < design_space.lower)
                or np.any(samples > design_space.upper)
                or np.any(raw_padding < design_space.lower)
                or np.any(raw_padding > design_space.upper)
            ):
                raise ValueError("candidate_sampler samples must lie within design_space")
            sampling_box_before = _combined_sampling_box(before_regions, component_layout)
            if candidate_sampler is not sample_individual_feasible and any(
                not np.all(region.classify(samples[:, indices]).is_inside)
                for region, indices in zip(before_regions, component_layout.indices, strict=True)
            ):
                raise ValueError("candidate_sampler samples must lie inside candidate regions")
            if np.any(raw_padding < sampling_box_before.lower) or np.any(
                raw_padding > sampling_box_before.upper
            ):
                raise ValueError("candidate_sampler padding_samples must lie inside sampling_box")
            padding = _adjust_padding(
                raw_padding,
                sampling_box_before,
                minimum_padding,
                maximum_padding,
                padding_sampler,
                generator,
                sampler_counts,
            )
            generate_time = perf_counter() - start
            start = perf_counter()
            evaluation_data = evaluate(evaluator, samples)
            evaluate_time = perf_counter() - start
            total_evaluations += requested
            phase_evaluations[phase] += samples.shape[0]
            phase_batches[phase] += 1
            start = perf_counter()
            labels = label_evaluation(
                evaluation_data,
                config.requirement_space,
                performance_scoring=config.performance_scoring,
            )
            label_time = perf_counter() - start
            start = perf_counter()
            purity = float(np.count_nonzero(labels.is_acceptable) / requested)
            acceptable_count = int(np.count_nonzero(labels.is_acceptable))
            useful_count = int(np.count_nonzero(labels.is_useful))
            joint_count = int(np.count_nonzero(labels.is_acceptable_and_useful))
            count_time = perf_counter() - start
            last_joint_count = joint_count
            if config.allows_logging(logging.DEBUG):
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
            # Growth-rate policy, once per exploration batch, right after the rollback
            # decision. The update compares the products of the component measures of the
            # grown and the accepted regions.
            next_rate = rate
            growth_rate_update: GrowthRateUpdate | None = None
            growth_rate_after_rollback: float | None = None
            if phase is OptimizationPhase.EXPLORATION:
                start = perf_counter()
                next_rate, growth_rate_update = _update_growth_rate(
                    rate,
                    rollback,
                    purity,
                    float(np.prod(before_measure)),
                    current_measure,
                    design_space.dimension,
                    config,
                )
                if growth_rate_update is GrowthRateUpdate.REDUCED_AFTER_ROLLBACK:
                    growth_rate_after_rollback = next_rate
                adapt_time = perf_counter() - start
            if (rollback or invalid_sample) and config.allows_logging(logging.WARNING):
                _LOGGER.warning(
                    "component SSO %s iteration %d kept the prior regions because "
                    "the sample was unsuitable for trimming%s",
                    phase.value,
                    iteration + 1,
                    ""
                    if growth_rate_after_rollback is None
                    else f"; the growth rate is reduced to {growth_rate_after_rollback:g}",
                )
            purity_satisfied = (
                phase is OptimizationPhase.CONSOLIDATION
                and purity >= config.consolidation_purity
                and not invalid_sample
            )
            if phase is OptimizationPhase.CONSOLIDATION:
                # The last evaluated consolidation batch decides consolidation-complete, also
                # with fixed iterations, where purity does not stop the run.
                consolidation_purity_satisfied = purity_satisfied
            shape_time: float | None = None
            prepare_time: float | None = None
            order_time: float | None = None
            trim_time: float | None = None
            leanness_time: float | None = None
            measure_time: float | None = None
            after_regions = regions
            if rollback:
                # A rolled-back batch keeps the accepted regions, whose measures the run holds.
                after_measure = accepted_measures
            elif phase is OptimizationPhase.CONSOLIDATION:
                # Consolidation samples the current regions, so their pre-trim measures are the
                # measures of the regions that the batch keeps unless it trims them.
                after_measure = before_measure
                measure_time = pre_trim_measure_time
            else:
                start = perf_counter()
                after_measure = _component_measures(regions, config.measure_options)
                measure_time = perf_counter() - start
            trimming_diagnostics: tuple[CutDiagnostics, ...] = ()
            padding_used = np.empty((0, design_space.dimension), dtype=float)
            shape_samples = np.empty((0, design_space.dimension), dtype=float)
            trim = None
            trim_kept_regions = False
            lean_work: _TrimWork | None = None
            reused_count = 0
            # An accepted batch replaces the regions: a trimmed batch, or a pure
            # consolidation batch whose regions iteration leanness may make leaner.
            accepted = not rollback and not invalid_sample
            performed_trim = accepted and not purity_satisfied
            if performed_trim:
                try:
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
                        shape_controls,
                        sampler_counts,
                    )
                except SamplingLimitError as error:
                    # Shape completion used its proposal or batch budget. This iteration
                    # cannot trim, so stop with the last accepted regions. Its evaluated
                    # Charge the sampler proposals of the interrupted iteration as well.
                    sampler_counts.charge(error.attempted_count, error.batches)
                    work_stop_reason = SsoTerminationReason.WORK_LIMIT
                    if config.allows_logging(logging.WARNING):
                        _LOGGER.warning(
                            "component SSO %s iteration %d stopped at a sampling limit: %s",
                            phase.value,
                            iteration + 1,
                            error,
                        )
                    break
                reused_count = prepared.considered_samples.shape[0] - samples.shape[0]
                trimming_samples = prepared.samples
                trimming_acceptable = prepared.acceptable
                trimming_useful = prepared.useful
                trimming_score = prepared.score
                trimming_padding = prepared.is_padding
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
                        measure_regions=trim_measures_regions,
                    )
                except GeometryUnavailableError as error:
                    # A trimmed region could not be measured. Keep the last accepted
                    # regions and continue; the run reports the incomplete trim. The order
                    # ran inside the failed call, so its seconds stay in the trim time.
                    trim = _unavailable_trim(regions, error.status, config.measure_options)
                    order_time = None
                    trim_kept_regions = True
                elapsed = perf_counter() - start
                trim_time = elapsed if order_time is None else max(elapsed - order_time, 0.0)
                after_regions, after_measure = trim.regions, trim.component_measure
                trimming_diagnostics = trim.diagnostics
                # Iteration leanness follows every trim with available regions, also a search
                # that stopped at maximum_trimming_passes, as in box SSO. A dropped proposal
                # sets the search incomplete and blocks convergence, but the regions and the
                # evidence stay valid, so leanness still runs. Only a trim that kept its
                # regions, because a trimmed region was unavailable, skips leanness.
                if config.apply_leanness is LeannessPolicy.ALWAYS and not trim_kept_regions:
                    start = perf_counter()
                    lean_work = _TrimWork(
                        config.save_trimming_diagnostics,
                        proposed=trim.candidates_proposed,
                        completed=trim.candidates_completed,
                        diagnostics_generated=trim.diagnostics_generated,
                    )
                    after_regions, lean_measure, lean_diagnostics, measure_time = (
                        _apply_component_leanness(
                            trimming_samples,
                            trimming_acceptable,
                            trimming_useful,
                            trimming_padding,
                            trimming_score,
                            after_regions,
                            component_layout,
                            config,
                            generator,
                            lean_work,
                        )
                    )
                    leanness_time = max(perf_counter() - start - measure_time, 0.0)
                    if lean_measure is None and not trim_measures_regions:
                        # The trim skipped its measures, and the leaner regions have none. The
                        # iteration falls back to the trimmed regions and measures them now.
                        start = perf_counter()
                        try:
                            lean_measure = _component_measures(trim.regions, config.measure_options)
                        except GeometryUnavailableError as error:
                            # A trimmed region has no measure either. Keep the last accepted
                            # regions, as for a trim whose region cannot be measured.
                            trim = _unavailable_trim(regions, error.status, config.measure_options)
                            trim_kept_regions = True
                            lean_work = None
                            after_regions, after_measure = trim.regions, trim.component_measure
                        measure_time += perf_counter() - start
                    if lean_measure is not None:
                        after_measure = lean_measure
                if lean_work is not None:
                    trimming_diagnostics += lean_diagnostics
                    trim = replace(
                        trim,
                        search_complete=(
                            False if lean_work.trimming_unavailable else trim.search_complete
                        ),
                        candidates_proposed=lean_work.proposed,
                        candidates_completed=lean_work.completed,
                        diagnostics_generated=lean_work.diagnostics_generated,
                        trimming_geometry_evidence=trim.trimming_geometry_evidence
                        + tuple(lean_work.trimming_unavailable),
                    )
                last_trimming_data = (
                    trimming_samples,
                    trimming_acceptable,
                    trimming_useful,
                    trimming_padding,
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
            elif purity_satisfied:
                # Purity skips ordinary trimming, not leanness. The considered rows (reused
                # earlier rows, then this batch) evaluate the retained candidate, so they stay
                # evidence for later reuse, iteration leanness, final leanness, and the
                # witness check.
                considered_samples = samples
                considered_labels = labels
                if config.reuse_previous_samples and previous_labels is not None:
                    considered_samples, considered_labels = _reused_rows(
                        previous_samples,
                        previous_labels,
                        samples,
                        labels,
                        config.maximum_reused_samples,
                    )
                reused_count = considered_samples.shape[0] - samples.shape[0]
                considered_padding = np.zeros(considered_samples.shape[0], dtype=bool)
                last_trimming_data = (
                    considered_samples,
                    considered_labels.is_acceptable,
                    considered_labels.is_useful,
                    considered_padding,
                    considered_labels.score,
                )
                if config.reuse_previous_samples:
                    previous_samples = considered_samples
                    previous_labels = considered_labels
                if config.apply_leanness is LeannessPolicy.ALWAYS:
                    start = perf_counter()
                    lean_work = _TrimWork(config.save_trimming_diagnostics)
                    after_regions, lean_measure, lean_diagnostics, measure_time = (
                        _apply_component_leanness(
                            *last_trimming_data,
                            regions,
                            component_layout,
                            config,
                            generator,
                            lean_work,
                        )
                    )
                    leanness_time = max(perf_counter() - start - measure_time, 0.0)
                    if lean_measure is not None:
                        after_measure = lean_measure
                    trimming_diagnostics = lean_diagnostics
                    if lean_work.trimming_unavailable:
                        # The leaner regions are unavailable; the run keeps the measured
                        # regions and reports the incomplete search.
                        geometry_unavailable = incomplete_trim_reason is (
                            SsoTerminationReason.GEOMETRY_UNAVAILABLE
                        ) or any(
                            item.status != "work-limit" for item in lean_work.trimming_unavailable
                        )
                        incomplete_trim_reason = (
                            SsoTerminationReason.GEOMETRY_UNAVAILABLE
                            if geometry_unavailable
                            else SsoTerminationReason.WORK_LIMIT
                        )
            before_box = sampling_box_before
            after_box = _combined_sampling_box(after_regions, component_layout)
            # A rolled-back or invalid batch cannot converge, so its convergence test does not
            # run and its time stays None.
            geometry_evidence: tuple[GeometryEvidence, ...] = ()
            converged = False
            convergence_time: float | None = None
            if accepted:
                start = perf_counter()
                # Compare each component with its prior geometry only when the iteration can
                # converge: a comparison can solve linear programs or build corner partitions.
                # The save_geometry_change diagnostic compares every accepted exploration
                # batch; the extra comparisons change no decision, because convergence also
                # tests the conditions below. An unavailable comparison stays explicit and
                # cannot certify convergence.
                can_converge = (
                    not config.fixed_exploration_iterations
                    and regions_defined
                    and (trim is None or trim.search_complete is not False)
                    and purity >= config.exploration_purity
                )
                if (
                    phase is OptimizationPhase.EXPLORATION
                    and performed_trim
                    and regions_defined
                    and (can_converge or config.save_geometry_change)
                ):
                    geometry_evidence = (
                        tuple(
                            geometry_change_evidence(prior, current, policy=config.geometry_work)
                            for prior, current in zip(regions, after_regions, strict=True)
                        )
                        if config.geometry_change is None
                        else _custom_geometry_evidence(config, tuple(regions), tuple(after_regions))
                    )
                if can_converge and geometry_evidence:
                    geometry_incomplete = any(not item.complete for item in geometry_evidence)
                converged = _component_converged(
                    phase=phase,
                    performed_trim=performed_trim
                    and (trim is None or trim.search_complete is not False),
                    purity=purity,
                    purity_satisfied=purity_satisfied,
                    options=config,
                    geometry_evidence=geometry_evidence,
                )
                convergence_time = perf_counter() - start
            regions_defined = regions_defined or accepted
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
                    sampler_proposals=sampler_counts.proposals - prior_proposals,
                    sampler_batches=sampler_counts.batches - prior_batches,
                    reused_samples=reused_count,
                    growth_rate_update=growth_rate_update,
                    growth_rate_after_rollback=growth_rate_after_rollback,
                    leanness_work=lean_work,
                )
            )
            # An incomplete search stopped at a work limit when the pass cap refused a further
            # requested pass or a geometry budget ran out. Only unavailable geometry is not a
            # work limit. The built-in trimmer reports the cap refusal. A custom trimmer that
            # does not report it counts as stopped at the cap when it used every allowed pass.
            record = records[-1]
            stopped_at_pass_cap = trim is not None and (
                trim.stopped_at_pass_cap
                if trim.stopped_at_pass_cap is not None
                else config.maximum_trimming_passes is not None
                and trim.passes_completed is not None
                and trim.passes_completed >= config.maximum_trimming_passes
            )
            if record.trimming_search_complete is False and (
                stopped_at_pass_cap
                or any(item.status == "work-limit" for item in record.trimming_geometry_evidence)
            ):
                trimming_search_incomplete = True
            if config.allows_logging(logging.INFO):
                _LOGGER.info(
                    "component SSO %s iteration %d: purity=%.6g measure=%.6g",
                    phase.value,
                    iteration + 1,
                    purity,
                    float(np.prod(after_measure)) if accepted else current_measure,
                )
            rate = next_rate
            if accepted:
                regions = after_regions
                accepted_measures = after_measure
                current_measure = float(np.prod(after_measure))
                if phase is OptimizationPhase.EXPLORATION:
                    previous_samples = samples
                    previous_labels = labels
            if invalid_sample:
                invalid_sample_stopped_run = True
                break
            if converged:
                # Each phase sets only its own fact, so a consolidation stop keeps the
                # exploration convergence that came before it.
                if phase is OptimizationPhase.EXPLORATION:
                    exploration_converged = True
                else:
                    consolidation_converged = True
                break
    # Final processing: final leanness, the final measures, the witness check, the stop
    # classification, and the final geometry evidence. FinalizationTimings keeps its seconds
    # apart from the iteration records.
    finalization_start = perf_counter()
    final_leanness_seconds: float | None = None
    final_leanness: ComponentFinalLeanness | None = None
    # Final leanness follows the same rule as box SSO: it applies after every stop reason.
    # A stop never replaces the regions before it records them, so `regions` and
    # `last_trimming_data` come from the same completed iteration. Its work has its own
    # record, so the iteration records describe iteration work only.
    if (
        config.apply_leanness in (LeannessPolicy.ALWAYS, LeannessPolicy.END_ONLY)
        and last_trimming_data is not None
    ):
        start = perf_counter()
        final_lean_work = _TrimWork(config.save_trimming_diagnostics)
        regions, _, final_lean_diagnostics, _ = _apply_component_leanness(
            *last_trimming_data,
            regions,
            component_layout,
            config,
            generator,
            final_lean_work,
        )
        final_leanness_seconds = perf_counter() - start
        final_leanness = ComponentFinalLeanness(
            search_complete=not final_lean_work.trimming_unavailable,
            shortcut_trials=final_lean_work.leanness_shortcut_trials,
            rank_deficient_trials=final_lean_work.rank_deficient_trials,
            combined_updates=final_lean_work.combined_updates,
            per_removal_updates=final_lean_work.per_removal_updates,
            combined_update_fallbacks=final_lean_work.combined_update_fallbacks,
            candidates_proposed=final_lean_work.proposed,
            candidates_completed=final_lean_work.completed,
            diagnostics_generated=final_lean_work.diagnostics_generated,
            trimming_diagnostics=final_lean_diagnostics,
            trimming_geometry_evidence=tuple(final_lean_work.trimming_unavailable),
        )
        # An unavailable final leanness is a work or geometry fact of the run, unless a work
        # limit or unavailable geometry already ended the run. The final leanness record keeps
        # the evidence.
        if final_lean_work.trimming_unavailable and work_stop_reason is None:
            work_stop_reason = (
                SsoTerminationReason.GEOMETRY_UNAVAILABLE
                if any(item.status != "work-limit" for item in final_lean_work.trimming_unavailable)
                else SsoTerminationReason.WORK_LIMIT
            )
    # Final measures with the measure policy of the run: the estimate of a region with an
    # estimator keeps its evidence, and another region gives its exact measure.
    final_estimates = tuple(
        _region_measure_estimate(final_region, config.measure_options, component)
        for component, final_region in enumerate(regions)
    )
    final_values: list[float | None] = []
    for final_region, estimate in zip(regions, final_estimates, strict=True):
        value = final_region.measure if estimate is None else estimate.value
        # Cut planes or fitted hull facets make the region differ from its sampling box, so
        # a missing measure of such a region stays unavailable.
        has_own_geometry = (
            isinstance(final_region, (PlanarRegion, CornerRemovalRegion)) and final_region.cuts
        ) or (isinstance(final_region, ConvexHullRegion) and final_region.equations is not None)
        if value is None and not has_own_geometry:
            value = final_region.sampling_box.measure
        final_values.append(value)
    final_components = (
        None
        if any(value is None for value in final_values)
        else np.asarray(final_values, dtype=float)
    )
    # Retained-evidence check: a witness is an acceptable and useful evaluated row of the
    # latest accepted evidence, not a padding or shape row, inside every returned component
    # region. It is sampled evidence, not a proof of feasibility at unsampled designs.
    has_useful_retained_evidence = False
    if last_trimming_data is not None:
        witness_samples, witness_acceptable, witness_useful, witness_padding, _ = last_trimming_data
        witness = witness_acceptable & witness_useful & ~witness_padding
        for final_region, indices in zip(regions, component_layout.indices, strict=True):
            witness = witness & final_region.classify(witness_samples[:, indices]).is_inside
        has_useful_retained_evidence = bool(np.any(witness))
    # Classify the stop from the facts in the SsoTerminationReason priority: not-run, a missing
    # witness, consolidation purity, exploration convergence, work limits and incomplete
    # trims, then the evaluation caps and the iteration limit. Every triggered reason stays
    # in termination_reasons.
    termination_reasons = _classify_termination(
        config,
        exploration_evaluations=phase_evaluations[OptimizationPhase.EXPLORATION],
        consolidation_evaluations=phase_evaluations[OptimizationPhase.CONSOLIDATION],
        has_consolidation_phase=consolidation_iterations > 0,
        invalid_sample_stopped_run=invalid_sample_stopped_run,
        has_useful_retained_evidence=has_useful_retained_evidence,
        consolidation_purity_satisfied=consolidation_purity_satisfied,
        exploration_converged=exploration_converged,
        work_stop_reason=work_stop_reason,
        incomplete_trim_reason=incomplete_trim_reason,
        total_cap_refused=total_cap_refused,
        exploration_cap_refused=phase_cap_refused[OptimizationPhase.EXPLORATION],
        consolidation_cap_refused=phase_cap_refused[OptimizationPhase.CONSOLIDATION],
        geometry_incomplete=geometry_incomplete,
    )
    termination_reason = _primary_termination(termination_reasons)
    if (
        termination_reason is SsoTerminationReason.NO_VALID_SAMPLE
        and all(record.number_acceptable_designs == 0 for record in records)
        and config.allows_logging(logging.WARNING)
    ):
        _LOGGER.warning(
            "component SSO found no acceptable sampled design in any iteration; "
            "check that the initial design satisfies the requirements"
        )
    final_geometry_evidence = tuple(
        geometry_change_evidence(region, region, policy=config.geometry_work) for region in regions
    )
    finalization_end = perf_counter()
    return ComponentOptimizationResult(
        initial_design=initial,
        design_space=design_space,
        options=config,
        effective_options=effective_options,
        evaluator_snapshot=evaluator_snapshot,
        operation_summary=_operation_summary(
            config,
            exploration_evaluations=phase_evaluations[OptimizationPhase.EXPLORATION],
            consolidation_evaluations=phase_evaluations[OptimizationPhase.CONSOLIDATION],
            exploration_iterations=phase_batches[OptimizationPhase.EXPLORATION],
            consolidation_iterations=phase_batches[OptimizationPhase.CONSOLIDATION],
            total_cap_refused=total_cap_refused,
            exploration_cap_refused=phase_cap_refused[OptimizationPhase.EXPLORATION],
            consolidation_cap_refused=phase_cap_refused[OptimizationPhase.CONSOLIDATION],
            consolidation_purity_satisfied=consolidation_purity_satisfied,
            exploration_converged=exploration_converged,
            consolidation_converged=consolidation_converged,
            last_batch_invalid=last_joint_count == 0,
            trimming_search_incomplete=trimming_search_incomplete,
        ),
        finalization_timings=FinalizationTimings(
            leanness=final_leanness_seconds, total=finalization_end - finalization_start
        ),
        elapsed_seconds=finalization_end - run_start,
        initial_rng_state=initial_state,
        has_useful_retained_evidence=has_useful_retained_evidence,
        iterations=tuple(records),
        candidate_regions=tuple(regions),
        component_indices=component_layout.indices,
        termination_reason=termination_reason,
        termination_reasons=termination_reasons,
        final_component_measure=final_components,
        final_measure_estimates=final_estimates,
        final_measure=_finite_product(final_components),
        final_geometry_evidence=final_geometry_evidence,
        trimming_geometry_evidence=tuple(
            evidence for record in records for evidence in record.trimming_geometry_evidence
        )
        + (() if final_leanness is None else final_leanness.trimming_geometry_evidence),
        sampler_proposals=sampler_counts.proposals,
        sampler_batches=sampler_counts.batches,
        final_leanness=final_leanness,
        leanness_combined_updates=_leanness_total(
            [record.leanness_combined_updates for record in records],
            None if final_leanness is None else final_leanness.combined_updates,
        ),
        leanness_per_removal_updates=_leanness_total(
            [record.leanness_per_removal_updates for record in records],
            None if final_leanness is None else final_leanness.per_removal_updates,
        ),
        leanness_combined_update_fallbacks=_leanness_total(
            [record.leanness_combined_update_fallbacks for record in records],
            None if final_leanness is None else final_leanness.combined_update_fallbacks,
        ),
    )


def _leanness_total(iteration_counts: Sequence[int | None], final_count: int | None) -> int | None:
    """Return the run total of one leanness count, or None when no leanness ran.

    Parameters
    ----------
    iteration_counts : sequence of int or None
        Count of each iteration record; ``None`` for an iteration without leanness.
    final_count : int or None
        Count of the final leanness, or ``None`` when it did not run.

    Returns
    -------
    int or None
        Sum of the available counts, or ``None`` when every count is unavailable. A recorded
        zero is a count, so a run whose leanness did no such work gives 0.
    """
    available = [count for count in (*iteration_counts, final_count) if count is not None]
    return sum(available) if available else None


def _finite_product(values: FloatArray | None) -> float | None:
    """Return the product of measures, or None when it is unavailable.

    Parameters
    ----------
    values : FloatArray or None
        Nonnegative measures, or ``None``.

    Returns
    -------
    float or None
        Finite product. ``None`` for ``None`` or a product that overflows, so a summary failure
        keeps the completed run.
    """
    if values is None:
        return None
    product = float(np.prod(values))
    return product if np.isfinite(product) else None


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
        normalized measures, and change ratios are dimensionless. A design-space volume that
        is not finite makes the matching normalized series ``None``, and the completed run
        stays available.

    Notes
    -----
    Change ratios divide each iteration by its predecessor. A ratio after a zero or nonfinite
    predecessor, or with a nonfinite quotient, is NaN. The first iteration has a zero
    predecessor, so the leading entry is NaN.
    """

    records = result.iterations
    evaluations = np.asarray([item.number_evaluated_samples for item in records], dtype=int)
    lengths = result.design_space.lengths
    full = _finite_product(lengths)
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
    component_scale = (
        np.where(component_full != 0.0, component_full, np.nan)
        if np.all(np.isfinite(component_full))
        else None
    )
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
        normalized_component_measure_before_trim=(
            None if component_scale is None else component_before / component_scale
        ),
        normalized_component_measure_after_trim=(
            None if component_scale is None else component_after / component_scale
        ),
        ratio_component_measure_change_before_trim=_change_ratio(component_before),
        ratio_component_measure_change_after_trim=_change_ratio(component_after),
        time_elapsed_shape=_stage_times(records, "shape"),
        time_elapsed_prepare=_stage_times(records, "prepare"),
    )
