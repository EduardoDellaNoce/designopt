"""Component-wise solution-space trimming and stochastic optimization.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

import numpy as np

from .box import trimming_order
from .evaluation import DesignEvaluator, evaluate, label_evaluation
from .models import (
    BoolArray,
    Box,
    ComponentIterationRecord,
    ComponentOptimizationResult,
    ComponentRunMetrics,
    ComponentSsoOptions,
    FloatArray,
    IterationTimings,
    OptimizationPhase,
    coerce_box,
)
from .regions import (
    CandidateRegion,
    ComponentLayout,
    CornerCut,
    CornerRemovalRegion,
    PlanarCut,
    PlanarRegion,
    RegionDefinition,
    SamplingResult,
    sample_individual_feasible,
)


@dataclass(frozen=True, slots=True)
class ComponentTrimResult:
    regions: tuple[CandidateRegion, ...]
    component_measure: FloatArray
    cuts: tuple[PlanarCut | CornerCut | None, ...]
    diagnostics: tuple[CutDiagnostics, ...] = ()


@dataclass(frozen=True, slots=True)
class CutDiagnostics:
    """Observed consequences of applying one candidate cut."""

    component_index: int
    cut: PlanarCut | CornerCut
    viable_inside: int
    excluded_inside: int
    excluded_removed: int
    nonexcluded_inside: int
    component_measure: float
    total_measure: float


class CutCostStrategy(Protocol):
    """Rank cuts proposed within one component; larger values are preferred."""

    def __call__(self, diagnostic: CutDiagnostics) -> tuple[float, ...]: ...


class ComponentChoiceStrategy(Protocol):
    """Rank the best proposals from different components."""

    def __call__(self, diagnostic: CutDiagnostics) -> tuple[float, ...]: ...


def preserve_viable_cut_cost(diagnostic: CutDiagnostics) -> tuple[float, ...]:
    """Prefer viable preservation, removal effectiveness, then component size."""

    return (
        float(diagnostic.viable_inside),
        float(diagnostic.excluded_removed),
        diagnostic.component_measure,
    )


def balanced_component_choice(diagnostic: CutDiagnostics) -> tuple[float, ...]:
    """Prefer globally viable cuts, then rejected removal and total measure."""

    return (
        float(diagnostic.viable_inside),
        float(diagnostic.excluded_removed),
        diagnostic.total_measure,
    )


def _strategy_ranking(
    strategy: CutCostStrategy | ComponentChoiceStrategy,
    diagnostic: CutDiagnostics,
    name: str,
) -> tuple[float, ...]:
    ranking = strategy(diagnostic)
    if not ranking or any(not np.isfinite(value) for value in ranking):
        raise ValueError(f"{name} must return a nonempty finite tuple")
    return ranking


def planar_cut_candidates(
    remove: object,
    keep: object,
    *,
    slack: float = 0.5,
) -> tuple[PlanarCut, ...]:
    """Construct separating planes from a rejected point toward retained references."""

    rejected = np.asarray(remove, dtype=float)
    retained = np.asarray(keep, dtype=float)
    if rejected.ndim != 1 or retained.ndim != 2 or retained.shape[1] != rejected.size:
        raise ValueError("remove/keep dimensions differ")
    if not 0 <= slack <= 1:
        raise ValueError("slack must lie in [0, 1]")
    if retained.shape[0] == 0:
        return ()
    center = np.mean(retained, axis=0)
    references = np.vstack((retained, center[None, :]))
    scale = np.ptp(retained, axis=0)
    scale = np.where(scale > np.finfo(float).eps, scale, 1.0)
    cuts: list[PlanarCut] = []
    for reference in references:
        normal = reference - rejected
        if np.linalg.norm(normal / scale) <= np.finfo(float).eps:
            continue
        anchor = rejected * slack + reference * (1 - slack)
        cuts.append(PlanarCut(anchor, normal, scale))
    return tuple(cuts)


def corner_cut_candidates(
    remove: object,
    keep: object,
    *,
    away_only: bool = True,
    slack: float = 0.5,
) -> tuple[CornerCut, ...]:
    """Construct corner-orthant cuts anchored between reject and keep center."""

    rejected = np.asarray(remove, dtype=float)
    retained = np.asarray(keep, dtype=float)
    if rejected.ndim != 1 or retained.ndim != 2 or retained.shape[1] != rejected.size:
        raise ValueError("remove/keep dimensions differ")
    if retained.shape[0] == 0:
        return ()
    center = np.mean(retained, axis=0)
    anchor = rejected * slack + center * (1 - slack)
    directions: tuple[BoolArray, ...]
    if away_only:
        directions = (rejected >= center,)
    else:
        from .regions import all_corner_directions

        directions = all_corner_directions(rejected.size)
    return tuple(CornerCut(anchor, direction) for direction in directions)


def _append_cut(
    region: CandidateRegion,
    cut: PlanarCut | CornerCut,
    definition: RegionDefinition,
    *,
    prune_redundant: bool = True,
    detailed_redundancy: bool = True,
) -> CandidateRegion | None:
    if isinstance(region, PlanarRegion) and isinstance(cut, PlanarCut):
        return region.updated(
            (cut,),
            definition,
            prune_redundant=prune_redundant,
            detailed_redundancy=detailed_redundancy,
        )
    if isinstance(region, CornerRemovalRegion) and isinstance(cut, CornerCut):
        return region.updated((cut,), definition, prune_redundant=prune_redundant)
    return None


def trim_components(
    samples: object,
    is_viable: object,
    order: object,
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    *,
    slack: float = 0.5,
    cut_cost: CutCostStrategy = preserve_viable_cut_cost,
    component_choice: ComponentChoiceStrategy = balanced_component_choice,
    prune_redundant: bool = True,
    detailed_redundancy: bool = True,
) -> ComponentTrimResult:
    """Greedily add injectable, diagnosed cuts across component regions."""

    points = np.asarray(samples, dtype=float)
    viable = np.asarray(is_viable, dtype=bool)
    removal = np.asarray(order, dtype=int)
    if points.ndim != 2 or points.shape[1] != layout.dimension:
        raise ValueError("samples have the wrong dimension")
    if viable.shape != (points.shape[0],):
        raise ValueError("is_viable must have one value per sample")
    if removal.ndim == 1:
        removal = removal[:, None]
    if len(regions) != len(layout.indices):
        raise ValueError("regions and layout must have equal component counts")
    best_regions = tuple(regions)
    best_score = (-1, -1, -np.inf)
    best_cuts: tuple[PlanarCut | CornerCut | None, ...] = tuple(None for _ in regions)
    best_diagnostics: tuple[CutDiagnostics, ...] = ()
    for column in removal.T:
        current = list(regions)
        selected_cuts: list[PlanarCut | CornerCut | None] = [None] * len(regions)
        selected_diagnostics: list[CutDiagnostics] = []
        for remove_index in column:
            combined_inside = np.ones(points.shape[0], dtype=bool)
            for region, indices in zip(current, layout.indices, strict=True):
                combined_inside &= region.classify(points[:, indices]).is_inside
            if not combined_inside[remove_index]:
                continue
            component_proposals: list[
                tuple[CandidateRegion, int, PlanarCut | CornerCut, CutDiagnostics]
            ] = []
            for component, (region, indices) in enumerate(
                zip(current, layout.indices, strict=True)
            ):
                local = points[:, indices]
                keep = local[combined_inside & viable]
                cuts: tuple[PlanarCut | CornerCut, ...]
                if isinstance(region, PlanarRegion):
                    cuts = planar_cut_candidates(local[remove_index], keep, slack=slack)
                elif isinstance(region, CornerRemovalRegion):
                    cuts = corner_cut_candidates(local[remove_index], keep, slack=slack)
                else:
                    continue
                definition = RegionDefinition(local, viable)
                proposal_best: tuple[float, ...] | None = None
                proposal_region: CandidateRegion | None = None
                proposal_cut: PlanarCut | CornerCut | None = None
                proposal_diagnostic: CutDiagnostics | None = None
                for cut in cuts:
                    proposal = _append_cut(
                        region,
                        cut,
                        definition,
                        prune_redundant=prune_redundant,
                        detailed_redundancy=detailed_redundancy,
                    )
                    if proposal is None:
                        continue
                    inside = combined_inside & proposal.classify(local).is_inside
                    viable_kept = int(np.count_nonzero(inside & viable))
                    excluded_inside = int(np.count_nonzero(inside & ~viable))
                    excluded_removed = int(np.count_nonzero(~inside & ~viable))
                    nonexcluded_inside = int(np.count_nonzero(inside)) - excluded_inside
                    total_measure = float(
                        np.prod(
                            [
                                proposal.measure if index == component else item.measure
                                for index, item in enumerate(current)
                            ]
                        )
                    )
                    diagnostic = CutDiagnostics(
                        component,
                        cut,
                        viable_kept,
                        excluded_inside,
                        excluded_removed,
                        nonexcluded_inside,
                        proposal.measure,
                        total_measure,
                    )
                    ranking = _strategy_ranking(cut_cost, diagnostic, "cut_cost")
                    if proposal_best is None or ranking > proposal_best:
                        proposal_best = ranking
                        proposal_region = proposal
                        proposal_cut = cut
                        proposal_diagnostic = diagnostic
                if (
                    proposal_region is not None
                    and proposal_cut is not None
                    and proposal_diagnostic is not None
                ):
                    component_proposals.append(
                        (proposal_region, component, proposal_cut, proposal_diagnostic)
                    )
            if component_proposals:
                chosen = max(
                    component_proposals,
                    key=lambda item: _strategy_ranking(
                        component_choice, item[3], "component_choice"
                    ),
                )
                proposal_region, proposal_component, proposal_cut, diagnostic = chosen
                current[proposal_component] = proposal_region
                selected_cuts[proposal_component] = proposal_cut
                selected_diagnostics.append(diagnostic)
        combined_inside = np.ones(points.shape[0], dtype=bool)
        for region, indices in zip(current, layout.indices, strict=True):
            combined_inside &= region.classify(points[:, indices]).is_inside
        ranking = (
            int(np.count_nonzero(combined_inside & viable)),
            int(np.count_nonzero(~combined_inside & ~viable)),
            float(np.prod([region.measure for region in current])),
        )
        if ranking > best_score:
            best_regions = tuple(current)
            best_score = ranking
            best_cuts = tuple(selected_cuts)
            best_diagnostics = tuple(selected_diagnostics)
    measures = np.asarray([region.measure for region in best_regions], dtype=float)
    return ComponentTrimResult(best_regions, measures, best_cuts, best_diagnostics)


def optimize_components(
    evaluator: DesignEvaluator | Callable[[FloatArray], object],
    initial_design: Box | object | Sequence[CandidateRegion],
    design_space: Box,
    component_layout: ComponentLayout,
    *,
    options: ComponentSsoOptions | None = None,
    rng: np.random.Generator | None = None,
) -> ComponentOptimizationResult:
    """Approximate a Cartesian component solution space."""

    config = ComponentSsoOptions() if options is None else options
    generator = np.random.default_rng() if rng is None else rng
    initial_state = copy.deepcopy(generator.bit_generator.state)
    if component_layout.dimension != design_space.dimension:
        raise ValueError("component layout and design space dimensions differ")
    if isinstance(initial_design, Sequence) and not isinstance(
        initial_design, (Box, np.ndarray, list)
    ):
        regions: tuple[CandidateRegion, ...] = tuple(initial_design)
        initial: object = regions
    elif (
        isinstance(initial_design, (tuple, list))
        and initial_design
        and hasattr(initial_design[0], "classify")
    ):
        regions = tuple(initial_design)
        initial = regions
    else:
        initial_box = coerce_box(initial_design)
        regions = tuple(
            PlanarRegion(
                Box(design_space.lower[index], design_space.upper[index]),
                sampling_bounds=Box(initial_box.lower[index], initial_box.upper[index]),
            )
            for index in component_layout.indices
        )
        initial = initial_box
    if len(regions) != len(component_layout.indices):
        raise ValueError("initial regions and component count differ")
    records: list[ComponentIterationRecord] = []
    total_evaluations = 0
    rate = config.growth_rate
    exploration_iterations, consolidation_iterations = config.phase_iterations()
    previous_samples = np.empty((0, design_space.dimension), dtype=float)

    for phase, maximum in (
        (OptimizationPhase.EXPLORATION, exploration_iterations),
        (OptimizationPhase.CONSOLIDATION, consolidation_iterations),
    ):
        for iteration in range(maximum):
            start_total = perf_counter()
            before_regions = (
                tuple(region.expanded(rate) for region in regions)
                if phase is OptimizationPhase.EXPLORATION
                else regions
            )
            requested = config.sample_count(phase, iteration)
            if config.maximum_function_evaluations is not None:
                requested = min(requested, config.maximum_function_evaluations - total_evaluations)
                if requested <= 0:
                    break
            start = perf_counter()
            sampled: SamplingResult = sample_individual_feasible(
                before_regions,
                component_layout,
                requested,
                generator,
                maximum_padding=int(
                    config.maximum_padding
                    if isinstance(config.maximum_padding, int)
                    else config.maximum_padding[min(iteration, len(config.maximum_padding) - 1)]
                ),
            )
            samples = sampled.samples
            generate_time = perf_counter() - start
            if (
                phase is OptimizationPhase.CONSOLIDATION
                and config.reuse_previous_samples
                and previous_samples.size
            ):
                samples = np.vstack((samples, previous_samples))
            start = perf_counter()
            evaluation_data = evaluate(evaluator, samples)
            evaluate_time = perf_counter() - start
            total_evaluations += requested
            start = perf_counter()
            labels = label_evaluation(evaluation_data, config.requirement_space)
            label_time = perf_counter() - start
            count = samples.shape[0]
            purity = float(np.count_nonzero(labels.is_acceptable) / count) if count else 0.0
            before_measure = np.asarray([region.measure for region in before_regions], dtype=float)
            acceptable_count = int(np.count_nonzero(labels.is_acceptable))
            useful_count = int(np.count_nonzero(labels.is_useful))
            joint_count = int(np.count_nonzero(labels.is_acceptable_and_useful))
            rollback = acceptable_count == 0 or useful_count == 0 or joint_count == 0
            start = perf_counter()
            after_regions = regions
            after_measure = np.asarray([region.measure for region in regions], dtype=float)
            trimming_diagnostics: tuple[CutDiagnostics, ...] = ()
            if not rollback:
                order = trimming_order(
                    ~labels.is_acceptable,
                    labels.score,
                    mode=config.trimming_order,
                    rng=generator,
                )
                trim = trim_components(
                    samples,
                    labels.is_acceptable,
                    order,
                    before_regions,
                    component_layout,
                    slack=config.trimming_slack,
                    cut_cost=config.cut_cost or preserve_viable_cut_cost,
                    component_choice=config.component_choice or balanced_component_choice,
                    prune_redundant=config.prune_redundant_cuts,
                    detailed_redundancy=config.detailed_planar_redundancy,
                )
                after_regions, after_measure = trim.regions, trim.component_measure
                trimming_diagnostics = trim.diagnostics
            trim_time = perf_counter() - start
            before_box = Box(
                np.concatenate([region.sampling_box.lower for region in before_regions]),
                np.concatenate([region.sampling_box.upper for region in before_regions]),
            )
            after_box = Box(
                np.concatenate([region.sampling_box.lower for region in after_regions]),
                np.concatenate([region.sampling_box.upper for region in after_regions]),
            )
            records.append(
                ComponentIterationRecord(
                    phase=phase,
                    growth_rate=rate,
                    number_evaluated_samples=count,
                    number_good_designs=int(np.count_nonzero(labels.is_good_performance)),
                    number_physically_feasible_designs=int(
                        np.count_nonzero(labels.is_physically_feasible)
                    ),
                    number_acceptable_and_useful_designs=joint_count,
                    number_acceptable_designs=acceptable_count,
                    number_useful_designs=useful_count,
                    measure_before_trim=float(np.prod(before_measure)),
                    measure_after_trim=float(np.prod(after_measure)),
                    purity=purity,
                    evaluated_samples=samples.copy() if config.save_samples else None,
                    evaluation=evaluation_data if config.save_evaluation else None,
                    labels=labels if config.save_labels else None,
                    timings=IterationTimings(
                        grow=0.0,
                        generate=generate_time,
                        evaluate=evaluate_time,
                        label=label_time,
                        trim=trim_time,
                        total=perf_counter() - start_total,
                    ),
                    component_measure_before_trim=before_measure,
                    component_measure_after_trim=after_measure,
                    padding_samples=sampled.padding_samples if config.use_padding else None,
                    sampling_box_before_trim=before_box if config.save_spaces else None,
                    sampling_box_after_trim=after_box if config.save_spaces else None,
                    candidate_regions_before_trim=before_regions if config.save_spaces else None,
                    candidate_regions_after_trim=after_regions if config.save_spaces else None,
                    trimming_diagnostics=trimming_diagnostics,
                )
            )
            previous_samples = samples
            if not rollback:
                regions = after_regions
            if (
                phase is OptimizationPhase.CONSOLIDATION
                and not config.fixed_consolidation_iterations
                and purity >= config.consolidation_purity
            ):
                break
    return ComponentOptimizationResult(
        initial_design=initial,
        design_space=design_space,
        options=config,
        initial_rng_state=initial_state,
        iterations=tuple(records),
        candidate_regions=tuple(regions),
        component_indices=component_layout.indices,
    )


def postprocess_components(result: ComponentOptimizationResult) -> ComponentRunMetrics:
    records = result.iterations
    evaluations = np.asarray([item.number_evaluated_samples for item in records], dtype=int)
    before = np.asarray([item.measure_before_trim for item in records], dtype=float)
    after = np.asarray([item.measure_after_trim for item in records], dtype=float)
    full = float(np.prod(result.design_space.lengths))
    component_before = np.stack(
        [item.component_measure_before_trim for item in records], axis=0
    ) if records else np.empty((0, len(result.component_indices)))
    component_after = np.stack(
        [item.component_measure_after_trim for item in records], axis=0
    ) if records else np.empty((0, len(result.component_indices)))
    padding = np.asarray(
        [0 if item.padding_samples is None else item.padding_samples.shape[0] for item in records],
        dtype=int,
    )
    return ComponentRunMetrics(
        phase=tuple(item.phase for item in records),
        evaluations=evaluations,
        cumulative_evaluations=np.cumsum(evaluations),
        purity=np.asarray([item.purity for item in records]),
        measure_before_trim=before,
        measure_after_trim=after,
        normalized_measure=np.divide(after, full, out=np.zeros_like(after), where=full != 0),
        growth_rate=np.asarray([item.growth_rate for item in records]),
        cumulative_time=np.cumsum([item.timings.total for item in records]),
        generated_padding=padding,
        component_measure_before_trim=component_before,
        component_measure_after_trim=component_after,
    )
