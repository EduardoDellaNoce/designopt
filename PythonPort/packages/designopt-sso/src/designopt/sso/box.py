"""Axis-aligned solution-space optimization and metrics.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from time import perf_counter

import numpy as np

from .evaluation import DesignEvaluator, evaluate, label_evaluation
from .models import (
    BoolArray,
    Box,
    BoxIterationRecord,
    BoxOptimizationResult,
    BoxRunMetrics,
    BoxSsoOptions,
    CommonSsoOptions,
    DesignEvaluation,
    DesignLabels,
    FloatArray,
    IterationTimings,
    LeannessPolicy,
    OptimizationPhase,
    TrimmingOrderMode,
    TrimmingPasses,
    coerce_box,
)

_LOGGER = logging.getLogger(__name__)

BoxMeasure = Callable[[Box, float], float]


def box_measure_volume(box: Box, fraction_useful: float = 1.0, *, weight: object = 1.0) -> float:
    """Return useful weighted hypervolume of ``box``."""

    weights = np.broadcast_to(np.asarray(weight, dtype=float), box.lengths.shape)
    return float(fraction_useful * np.prod(box.lengths**weights))


def box_measure_minimum_length(
    box: Box,
    fraction_useful: float = 1.0,
    *,
    weight: object = 1.0,
) -> float:
    """Return the smallest weighted interval length.

    ``fraction_useful`` is accepted for compatibility with the common measure
    callback protocol but intentionally does not alter this measure.
    """

    del fraction_useful
    weights = np.broadcast_to(np.asarray(weight, dtype=float), box.lengths.shape)
    if np.any(weights <= 0):
        raise ValueError("weight must be positive")
    return float(np.min(box.lengths / weights))


def grow_box(box: Box, domain: Box, growth_rate: float) -> Box:
    """Grow both sides by ``growth_rate`` times the full domain width."""

    if box.dimension != domain.dimension:
        raise ValueError("box and domain must have equal dimensions")
    if growth_rate < 0 or not np.isfinite(growth_rate):
        raise ValueError("growth_rate must be finite and nonnegative")
    if np.any(box.lower < domain.lower) or np.any(box.upper > domain.upper):
        raise ValueError("box must lie inside domain")
    delta = growth_rate * domain.lengths
    return Box(
        np.maximum(box.lower - delta, domain.lower),
        np.minimum(box.upper + delta, domain.upper),
    )


def sample_box(box: Box, number_samples: int, rng: np.random.Generator) -> FloatArray:
    """Draw uniformly distributed sample-major points from a closed box."""

    if number_samples < 0:
        raise ValueError("number_samples must be nonnegative")
    return rng.uniform(box.lower, box.upper, size=(number_samples, box.dimension))


def trimming_order(
    is_exclude: object,
    score: object,
    *,
    mode: TrimmingOrderMode = TrimmingOrderMode.BOTH,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Return zero-based full-sample removal indices, one order per column."""

    exclude = np.asarray(is_exclude, dtype=bool)
    scores = np.asarray(score, dtype=float)
    if exclude.ndim != 1 or scores.shape != exclude.shape or np.any(~np.isfinite(scores)):
        raise ValueError("is_exclude and finite score must be equal one-dimensional arrays")
    indices = np.flatnonzero(exclude)
    if indices.size == 0:
        return np.empty((0, 0), dtype=int)
    ranked = indices[np.argsort(scores[indices], kind="stable")]
    if mode is TrimmingOrderMode.LOW_TO_HIGH:
        return ranked[:, None]
    if mode is TrimmingOrderMode.HIGH_TO_LOW:
        return ranked[::-1, None]
    if mode is TrimmingOrderMode.BOTH:
        return np.column_stack((ranked, ranked[::-1]))
    generator = np.random.default_rng() if rng is None else rng
    return generator.permutation(indices)[:, None]


def _candidate_statistics(
    box: Box,
    inside: BoolArray,
    viable: BoolArray,
    measure: BoxMeasure,
) -> tuple[float, int]:
    viable_count = int(np.count_nonzero(inside & viable))
    inside_count = int(np.count_nonzero(inside))
    fraction = viable_count / inside_count if inside_count else 0.0
    return float(measure(box, fraction)), viable_count


def trim_box(
    samples: object,
    is_viable: object,
    order: object,
    candidate_box: Box | None = None,
    *,
    measure: BoxMeasure = box_measure_volume,
    slack: float = 0.5,
    passes: TrimmingPasses = TrimmingPasses.FULL,
) -> tuple[Box, float]:
    """Trim a box by greedily removing nonviable samples.

    This algorithm uses viable-anchor passes and a
    measure/viable-count tie-break.
    """

    points = np.asarray(samples, dtype=float)
    viable = np.asarray(is_viable, dtype=bool)
    removal = np.asarray(order, dtype=int)
    if points.ndim != 2 or viable.shape != (points.shape[0],):
        raise ValueError("samples and is_viable have incompatible shapes")
    if not 0 <= slack <= 1:
        raise ValueError("slack must lie in [0, 1]")
    if removal.ndim == 1:
        removal = removal[:, None]
    if removal.ndim != 2 or np.any((removal < 0) | (removal >= points.shape[0])):
        raise ValueError("order must contain valid sample indices")
    initial = candidate_box or Box(np.min(points, axis=0), np.max(points, axis=0))
    initial_inside = initial.classify(points)[0]
    if removal.size == 0:
        initial_measure, _ = _candidate_statistics(initial, initial_inside, viable, measure)
        return initial, initial_measure

    best_box = initial
    best_measure = -np.inf
    best_viable_count = -1
    anchor_candidates = np.flatnonzero(viable & initial_inside)
    anchors: list[int | None]
    if passes is TrimmingPasses.SINGLE or anchor_candidates.size == 0:
        anchors = [None]
    else:
        anchors = [None, *(int(index) for index in anchor_candidates)]

    for anchor in anchors:
        included_from_anchor_pass = np.zeros(anchor_candidates.size, dtype=bool)
        for order_column in removal.T:
            current = initial
            inside = initial_inside.copy()
            for remove_index in order_column:
                if not inside[remove_index]:
                    continue
                candidate_best: Box | None = None
                candidate_inside: BoolArray | None = None
                candidate_measure = -np.inf
                candidate_viable = -1
                for dimension in range(points.shape[1]):
                    coordinate = points[:, dimension]
                    remove_value = coordinate[remove_index]
                    inside_viable = inside & viable
                    greater = coordinate[inside_viable & (coordinate >= remove_value)]
                    lesser = coordinate[inside_viable & (coordinate <= remove_value)]
                    closest_lower = float(np.min(greater)) if greater.size else None
                    closest_upper = float(np.max(lesser)) if lesser.size else None
                    for boundary, closest in ((0, closest_lower), (1, closest_upper)):
                        new_bound = (
                            float(remove_value)
                            if slack >= 1 or closest is None
                            else float(remove_value * slack + closest * (1 - slack))
                        )
                        if anchor is not None:
                            anchor_value = points[anchor, dimension]
                            allowed = (
                                anchor_value >= new_bound
                                if boundary == 0
                                else anchor_value <= new_bound
                            )
                            if not allowed:
                                continue
                        lower, upper = current.lower.copy(), current.upper.copy()
                        if boundary == 0:
                            lower[dimension] = new_bound
                        else:
                            upper[dimension] = new_bound
                        if np.any(lower > upper):
                            continue
                        candidate = Box(lower, upper)
                        candidate_mask = inside & (
                            coordinate >= new_bound if boundary == 0 else coordinate <= new_bound
                        )
                        value, viable_count = _candidate_statistics(
                            candidate, candidate_mask, viable, measure
                        )
                        if value > candidate_measure or (
                            value == candidate_measure and viable_count > candidate_viable
                        ):
                            candidate_best = candidate
                            candidate_inside = candidate_mask
                            candidate_measure = value
                            candidate_viable = viable_count
                if candidate_best is not None and candidate_inside is not None:
                    current, inside = candidate_best, candidate_inside
            value, viable_count = _candidate_statistics(current, inside, viable, measure)
            if value > best_measure or (value == best_measure and viable_count > best_viable_count):
                best_box, best_measure, best_viable_count = current, value, viable_count
            if passes is TrimmingPasses.REDUCED:
                included_from_anchor_pass |= inside[anchor_candidates]
        if passes is TrimmingPasses.REDUCED and np.all(included_from_anchor_pass):
            break
    return best_box, float(best_measure)


def make_box_lean(
    samples: object,
    is_keep: object,
    order: object,
    candidate_box: Box,
    *,
    slack: float = 0.5,
) -> Box:
    """Remove unsupported edges without removing any retained sample."""

    points = np.asarray(samples, dtype=float)
    keep = np.asarray(is_keep, dtype=bool)
    removal = np.asarray(order, dtype=int).reshape(-1)
    lean = candidate_box
    inside = lean.classify(points)[0]
    keep_reference = inside & keep
    for remove_index in removal:
        if not inside[remove_index]:
            continue
        for dimension in range(points.shape[1]):
            coordinate = points[:, dimension]
            remove_value = coordinate[remove_index]
            for boundary in (0, 1):
                remaining = (
                    coordinate >= remove_value
                    if boundary == 0
                    else coordinate <= remove_value
                )
                candidates = coordinate[inside & remaining & keep]
                closest = (
                    float(np.min(candidates)) if boundary == 0 and candidates.size else
                    float(np.max(candidates)) if boundary == 1 and candidates.size else
                    float(remove_value)
                )
                new_bound = float(remove_value * slack + closest * (1 - slack))
                lower, upper = lean.lower.copy(), lean.upper.copy()
                if boundary == 0:
                    lower[dimension] = new_bound
                else:
                    upper[dimension] = new_bound
                if np.any(lower > upper):
                    continue
                trial = Box(lower, upper)
                trial_inside = trial.classify(points)[0]
                if np.array_equal(trial_inside & keep, keep_reference):
                    lean, inside = trial, trial_inside
    return lean


def growth_rate_adaptation_linear(purity: float, target_purity: float) -> float:
    """Return the direct purity-to-target growth multiplier."""

    return float(np.divide(purity, target_purity))


def _growth_rate_adaptation_fallback(purity: float, target_purity: float) -> float:
    return float(
        np.divide(1 - target_purity, 1 - purity)
        if purity <= target_purity
        else np.divide(purity, target_purity)
    )


def growth_rate_adaptation_volume(
    purity: float,
    target_purity: float,
    dimension: int,
    acceptable_fraction_of_increase: float,
    *,
    minimum_growth_exponent: float = 1.0,
) -> float:
    """Adapt growth using the accepted-to-rejected volume-ratio model."""

    if not np.isfinite(acceptable_fraction_of_increase):
        return _growth_rate_adaptation_fallback(purity, target_purity)
    exponent = dimension - (dimension - minimum_growth_exponent) * acceptable_fraction_of_increase
    return float(
        (((1 - target_purity) * purity) / ((1 - purity) * target_purity)) ** (1 / exponent)
    )


def growth_rate_adaptation_volume_conservative(
    purity: float,
    target_purity: float,
    dimension: int,
    acceptable_fraction_of_increase: float,
    *,
    minimum_growth_exponent: float = 1.0,
) -> float:
    """Adapt growth using the conservative rejected-volume model."""

    if not np.isfinite(acceptable_fraction_of_increase):
        return _growth_rate_adaptation_fallback(purity, target_purity)
    exponent = dimension - (dimension - minimum_growth_exponent) * acceptable_fraction_of_increase
    return float(((1 - target_purity) / (1 - purity)) ** (1 / exponent))


def _adapt_growth(
    rate: float,
    purity: float,
    measure_grown: float,
    measure_previous: float,
    dimension: int,
    options: CommonSsoOptions,
) -> float:
    if purity >= 1 and options.do_not_adapt_on_full_purity:
        return rate
    clipped = float(np.clip(
        purity, options.minimum_purity_for_adaptation, options.maximum_purity_for_adaptation
    ))
    increase = measure_grown - measure_previous
    acceptable_increase = max(measure_grown * clipped - measure_previous, 0.0)
    fraction = acceptable_increase / increase if increase != 0 else np.nan
    if options.growth_adaptation is None:
        factor = growth_rate_adaptation_volume(
            clipped, options.target_accepted_fraction, dimension, fraction
        )
    else:
        factor = options.growth_adaptation(
            clipped, options.target_accepted_fraction, dimension, fraction
        )
    if not np.isfinite(factor) or factor < 0:
        raise ValueError("growth_adaptation must return a finite nonnegative factor")
    factor = float(np.clip(factor, options.minimum_growth_factor, options.maximum_growth_factor))
    return float(np.clip(rate * factor, options.minimum_growth_rate, options.maximum_growth_rate))


def _record(
    phase: OptimizationPhase,
    rate: float,
    samples: FloatArray,
    evaluation_data: DesignEvaluation,
    labels: DesignLabels,
    before: Box,
    after: Box,
    measure_before: float,
    measure_after: float,
    options: BoxSsoOptions,
    timings: IterationTimings,
) -> BoxIterationRecord:
    count = samples.shape[0]
    purity = float(np.count_nonzero(labels.is_acceptable) / count) if count else 0.0
    return BoxIterationRecord(
        phase=phase,
        growth_rate=rate,
        number_evaluated_samples=count,
        number_good_designs=int(np.count_nonzero(labels.is_good_performance)),
        number_physically_feasible_designs=int(np.count_nonzero(labels.is_physically_feasible)),
        number_acceptable_and_useful_designs=int(
            np.count_nonzero(labels.is_acceptable_and_useful)
        ),
        number_acceptable_designs=int(np.count_nonzero(labels.is_acceptable)),
        number_useful_designs=int(np.count_nonzero(labels.is_useful)),
        measure_before_trim=measure_before,
        measure_after_trim=measure_after,
        purity=purity,
        evaluated_samples=(
            samples.copy()
            if options.save_evaluated_samples or options.save_samples
            else None
        ),
        evaluation=evaluation_data if options.save_evaluation else None,
        labels=labels if options.save_labels else None,
        evaluation_output=(
            evaluation_data.metadata
            if options.save_evaluation_output or options.save_evaluation
            else None
        ),
        design_score=(
            labels.score.copy()
            if options.save_design_score or options.save_labels
            else None
        ),
        is_good_performance=(
            labels.is_good_performance.copy()
            if options.save_is_good_performance or options.save_labels
            else None
        ),
        is_physically_feasible=(
            labels.is_physically_feasible.copy()
            if options.save_is_physically_feasible or options.save_labels
            else None
        ),
        is_acceptable=(
            labels.is_acceptable.copy()
            if options.save_is_acceptable or options.save_labels
            else None
        ),
        is_useful=(
            labels.is_useful.copy()
            if options.save_is_useful or options.save_labels
            else None
        ),
        timings=timings,
        box_before_trim=(
            before
            if options.save_candidate_box_before_trim or options.save_spaces
            else None
        ),
        box_after_trim=(
            after
            if options.save_candidate_box_after_trim or options.save_spaces
            else None
        ),
    )


def optimize_box(
    evaluator: DesignEvaluator | Callable[[FloatArray], object],
    initial_box: Box | object,
    design_space: Box,
    *,
    options: BoxSsoOptions | None = None,
    rng: np.random.Generator | None = None,
) -> BoxOptimizationResult:
    """Approximate a box-shaped solution space with stochastic growth/trimming."""

    config = BoxSsoOptions() if options is None else options
    generator = config.random_generator(rng)
    initial = coerce_box(initial_box)
    if initial.dimension != design_space.dimension:
        raise ValueError("initial_box and design_space dimensions differ")
    if np.any(initial.lower < design_space.lower) or np.any(initial.upper > design_space.upper):
        raise ValueError("initial_box must lie within design_space")
    initial_state = copy.deepcopy(generator.bit_generator.state)
    measure_fn = box_measure_volume if config.measure is None else config.measure
    sampler = sample_box if config.sampler is None else config.sampler
    orderer = trimming_order if config.trimming_orderer is None else config.trimming_orderer
    trimmer = trim_box if config.trimmer is None else config.trimmer
    current = initial
    current_measure = float(measure_fn(current, 1.0))
    if not np.isfinite(current_measure):
        current_measure = 0.0
    rate = config.growth_rate
    previous_purity = 1.0
    previous_grown_measure = current_measure
    records: list[BoxIterationRecord] = []
    total_evaluations = 0
    last_leanness_data: tuple[FloatArray, DesignLabels] | None = None
    invalid_consolidation_sample = False
    exploration_iterations, consolidation_iterations = config.phase_iterations()

    for phase, maximum in (
        (OptimizationPhase.EXPLORATION, exploration_iterations),
        (OptimizationPhase.CONSOLIDATION, consolidation_iterations),
    ):
        for iteration in range(maximum):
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
                        current_measure,
                        current.dimension,
                        config,
                    )
                    adapt_time = perf_counter() - start
                start = perf_counter()
                before = grow_box(current, design_space, rate)
                grow_time = perf_counter() - start
            else:
                before = current
            requested = config.sample_count(phase, iteration)
            if config.maximum_function_evaluations is not None:
                remaining = config.maximum_function_evaluations - total_evaluations
                if requested > remaining:
                    break
            start = perf_counter()
            samples = np.asarray(sampler(before, requested, generator), dtype=float)
            generate_time = perf_counter() - start
            if samples.shape != (requested, before.dimension) or np.any(~np.isfinite(samples)):
                raise ValueError("sampler returned invalid samples")
            start = perf_counter()
            evaluation_data = evaluate(evaluator, samples)
            evaluate_time = perf_counter() - start
            total_evaluations += requested
            start = perf_counter()
            labels = label_evaluation(evaluation_data, config.requirement_space)
            last_leanness_data = (samples, labels)
            label_time = perf_counter() - start
            acceptable_count = int(np.count_nonzero(labels.is_acceptable))
            useful_count = int(np.count_nonzero(labels.is_useful))
            joint_count = int(np.count_nonzero(labels.is_acceptable_and_useful))
            purity = acceptable_count / requested if requested else 0.0
            useful_fraction = useful_count / requested if requested else 0.0
            if config.allows_logging("debug"):
                _LOGGER.debug(
                    "box SSO %s iteration %d counts: samples=%d good=%d "
                    "physically_feasible=%d acceptable=%d useful=%d joint=%d",
                    phase.value,
                    iteration + 1,
                    requested,
                    int(np.count_nonzero(labels.is_good_performance)),
                    int(np.count_nonzero(labels.is_physically_feasible)),
                    acceptable_count,
                    useful_count,
                    joint_count,
                )
            measure_before = float(measure_fn(before, useful_fraction))
            rollback = (
                acceptable_count == 0
                or useful_count == 0
                or joint_count == 0
                or (
                    phase is OptimizationPhase.EXPLORATION
                    and config.adaptive_growth
                    and purity < config.minimum_purity_reset
                )
            )
            if rollback and config.allows_logging("warn"):
                _LOGGER.warning(
                    "box SSO %s iteration %d kept the prior box because the "
                    "sample was unsuitable for trimming",
                    phase.value,
                    iteration + 1,
                )
            start = perf_counter()
            after, measure_after = current, current_measure
            if not rollback:
                order = orderer(
                    ~labels.is_acceptable,
                    labels.score,
                    mode=config.trimming_order,
                    rng=generator,
                )
                after, measure_after = trimmer(
                    samples,
                    labels.is_acceptable,
                    order,
                    before,
                    measure=measure_fn,
                    slack=config.trimming_slack,
                    passes=config.trimming_passes,
                )
                apply_lean = config.apply_leanness is LeannessPolicy.ALWAYS
                if apply_lean:
                    lean_order = orderer(
                        ~labels.is_useful,
                        labels.score,
                        mode=TrimmingOrderMode.LOW_TO_HIGH,
                        rng=generator,
                    )
                    after = make_box_lean(
                        samples,
                        labels.is_useful,
                        lean_order,
                        after,
                        slack=config.trimming_slack,
                    )
                    inside = after.classify(samples)[0]
                    fraction = (
                        np.count_nonzero(inside & labels.is_useful) / np.count_nonzero(inside)
                        if np.count_nonzero(inside)
                        else 0.0
                    )
                    measure_after = float(measure_fn(after, fraction))
            trim_time = perf_counter() - start
            converged = False
            if phase is OptimizationPhase.EXPLORATION and not config.fixed_exploration_iterations:
                denominator = max(abs(measure_after), np.finfo(float).eps)
                relative = abs(measure_after - current_measure) / denominator
                converged = relative < config.exploration_measure_tolerance
            if (
                phase is OptimizationPhase.CONSOLIDATION
                and not config.fixed_consolidation_iterations
            ):
                converged = purity >= config.consolidation_purity
            timings = IterationTimings(
                adapt_growth_rate=adapt_time,
                grow=grow_time,
                generate=generate_time,
                evaluate=evaluate_time,
                label=label_time,
                trim=trim_time,
                total=perf_counter() - start_total,
            )
            records.append(
                _record(
                    phase,
                    rate,
                    samples,
                    evaluation_data,
                    labels,
                    before,
                    after,
                    measure_before,
                    measure_after,
                    config,
                    timings,
                )
            )
            if config.allows_logging("info"):
                _LOGGER.info(
                    "box SSO %s iteration %d: purity=%.6g measure=%.6g",
                    phase.value,
                    iteration + 1,
                    purity,
                    current_measure,
                )
            previous_purity = purity
            previous_grown_measure = measure_before
            if not rollback:
                current, current_measure = after, measure_after
            elif phase is OptimizationPhase.CONSOLIDATION:
                invalid_consolidation_sample = True
            if converged:
                break
            if invalid_consolidation_sample:
                break
    if (
        config.apply_leanness in (LeannessPolicy.ALWAYS, LeannessPolicy.END_ONLY)
        and not invalid_consolidation_sample
        and last_leanness_data is not None
    ):
        samples, labels = last_leanness_data
        lean_order = orderer(
            ~labels.is_useful,
            labels.score,
            mode=TrimmingOrderMode.LOW_TO_HIGH,
            rng=generator,
        )
        current = make_box_lean(
            samples,
            labels.is_useful,
            lean_order,
            current,
            slack=config.trimming_slack,
        )
    return BoxOptimizationResult(
        initial_design=initial,
        design_space=design_space,
        options=config,
        initial_rng_state=initial_state,
        iterations=tuple(records),
        candidate_box=current,
    )


def postprocess_box(result: BoxOptimizationResult) -> BoxRunMetrics:
    """Convert a box optimization trace into aligned cumulative run metrics."""

    records = result.iterations
    evaluations = np.asarray([item.number_evaluated_samples for item in records], dtype=int)
    before = np.asarray([item.measure_before_trim for item in records], dtype=float)
    after = np.asarray([item.measure_after_trim for item in records], dtype=float)
    full = box_measure_volume(result.design_space)
    normalized = np.divide(after, full, out=np.zeros_like(after), where=full != 0)
    times = np.asarray([item.timings.total for item in records], dtype=float)
    return BoxRunMetrics(
        phase=tuple(item.phase for item in records),
        evaluations=evaluations,
        cumulative_evaluations=np.cumsum(evaluations),
        purity=np.asarray([item.purity for item in records], dtype=float),
        measure_before_trim=before,
        measure_after_trim=after,
        normalized_measure=normalized,
        growth_rate=np.asarray([item.growth_rate for item in records], dtype=float),
        cumulative_time=np.cumsum(times),
    )


