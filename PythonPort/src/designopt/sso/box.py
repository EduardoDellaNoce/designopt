"""Axis-aligned stochastic solution-space optimization.

This module implements the box variant of the Solution Space Optimization
(SSO) workflow.  A candidate hyperrectangle is repeatedly grown inside the
design domain, sampled, evaluated, and trimmed to exclude unacceptable
designs.  Arrays use sample-major shape ``(n_samples, n_variables)`` and all
indices are zero based.  Geometric values inherit the units of the design
variables; products of lengths therefore have the corresponding compound
units.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Sequence
from time import perf_counter

import numpy as np

from designopt.core.geometry import bounding_boxes
from designopt.core.geometry import grow_box as grow_box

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
    IntArray,
    IterationTimings,
    LeannessPolicy,
    OptimizationPhase,
    SsoIterationRecord,
    SsoTerminationReason,
    TrimmingOrderMode,
    TrimmingPasses,
    coerce_box,
)

_LOGGER = logging.getLogger(__name__)

BoxMeasure = Callable[[Box, float], float]


def box_measure_volume(box: Box, fraction_useful: float = 1.0, *, weight: object = 1.0) -> float:
    """Return the usefulness-weighted generalized volume of a box.

    Parameters
    ----------
    box : Box
        Hyperrectangle to measure.
    fraction_useful : float, default=1.0
        Fraction of sampled points considered useful.  The geometric volume
        is multiplied by this value.
    weight : array-like, default=1.0
        Per-dimension exponents, broadcast to ``(box.dimension,)``.

    Returns
    -------
    float
        ``fraction_useful * prod(box.lengths ** weight)``.
    """

    weights = np.broadcast_to(np.asarray(weight, dtype=float), box.lengths.shape)
    return float(fraction_useful * np.prod(box.lengths**weights))


def box_measure_minimum_length(
    box: Box,
    fraction_useful: float = 1.0,
    *,
    weight: object = 1.0,
) -> float:
    """Return the smallest weighted interval length of a box.

    ``fraction_useful`` is accepted for compatibility with the common measure
    callback protocol but intentionally does not alter this measure.

    Parameters
    ----------
    box : Box
        Hyperrectangle to measure.
    fraction_useful : float, default=1.0
        Ignored compatibility argument.
    weight : array-like, default=1.0
        Positive per-dimension divisors, broadcast to the box dimension.

    Returns
    -------
    float
        Minimum of ``box.lengths / weight``.

    Raises
    ------
    ValueError
        If any broadcast weight is nonpositive.
    """

    del fraction_useful
    weights = np.broadcast_to(np.asarray(weight, dtype=float), box.lengths.shape)
    if np.any(weights <= 0):
        raise ValueError("weight must be positive")
    return float(np.min(box.lengths / weights))


def sample_box(box: Box, number_samples: int, rng: np.random.Generator) -> FloatArray:
    """Draw independent uniformly distributed points from a box.

    Parameters
    ----------
    box : Box
        Sampling bounds.
    number_samples : int
        Number of points to draw; may be zero.
    rng : numpy.random.Generator
        Generator whose state is advanced by the draw.

    Returns
    -------
    numpy.ndarray
        Float array with shape ``(number_samples, box.dimension)``.

    Raises
    ------
    ValueError
        If ``number_samples`` is negative.
    """

    if number_samples < 0:
        raise ValueError("number_samples must be nonnegative")
    return rng.uniform(box.lower, box.upper, size=(number_samples, box.dimension))


def trimming_order(
    is_exclude: object,
    score: object,
    *,
    mode: TrimmingOrderMode = TrimmingOrderMode.BOTH,
    rng: np.random.Generator | None = None,
    order_preference: Callable[[FloatArray], object] | None = None,
) -> np.ndarray:
    """Order excluded samples for greedy trimming.

    Parameters
    ----------
    is_exclude : array-like of bool, shape (n_samples,)
        Mask selecting samples that may be removed.
    score : array-like of float, shape (n_samples,)
        Ranking score aligned with ``is_exclude``.
    mode : TrimmingOrderMode, default=TrimmingOrderMode.BOTH
        Ascending, descending, both, or random ordering policy.
    rng : numpy.random.Generator, optional
        Generator used only for random ordering.
    order_preference : callable, optional
        Custom low-level ordering callback receiving scores for excluded rows.
        It returns a zero-based permutation vector, or a matrix whose columns
        are independent permutations.  When supplied it takes precedence over
        ``mode``.

    Returns
    -------
    numpy.ndarray
        Integer array of zero-based sample indices.  Each column is one full
        removal order; the empty case has shape ``(0, 0)``.

    Raises
    ------
    ValueError
        If the masks are not aligned one-dimensional arrays or a score is not
        finite.
    """

    exclude = np.asarray(is_exclude, dtype=bool)
    scores = np.asarray(score, dtype=float)
    if exclude.ndim != 1 or scores.shape != exclude.shape or np.any(~np.isfinite(scores)):
        raise ValueError("is_exclude and finite score must be equal one-dimensional arrays")
    indices = np.flatnonzero(exclude)
    if indices.size == 0:
        return np.empty((0, 0), dtype=int)
    if order_preference is not None:
        preferred = np.asarray(order_preference(scores[indices]))
        if preferred.ndim == 1:
            preferred = preferred[:, None]
        if preferred.ndim != 2 or preferred.shape[0] != indices.size:
            raise ValueError("order_preference must return one permutation row per excluded sample")
        if not np.issubdtype(preferred.dtype, np.integer):
            raise ValueError("order_preference must return zero-based integer permutations")
        expected = np.arange(indices.size)
        if any(
            not np.array_equal(np.sort(preferred[:, column]), expected)
            for column in range(preferred.shape[1])
        ):
            raise ValueError("every order_preference column must be a complete permutation")
        return np.asarray(indices[preferred], dtype=np.int64)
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
    """Return candidate measure and viable count for an inclusion mask."""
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
    measure/viable-count tie-break.  Each requested order is tried, optionally
    with viable samples as anchors, and the candidate with greatest measure is
    returned; viable count breaks exact measure ties.

    Parameters
    ----------
    samples : array-like, shape (n_samples, n_variables)
        Evaluated design points.
    is_viable : array-like of bool, shape (n_samples,)
        Samples that a trim should preserve when possible.
    order : array-like of int, shape (n_removals,) or (n_removals, n_orders)
        Zero-based indices of points to remove in greedy order.
    candidate_box : Box, optional
        Starting box.  If omitted, the sample bounding box is used.
    measure : callable, default=box_measure_volume
        Called as ``measure(box, viable_fraction)``.
    slack : float, default=0.5
        Interpolation fraction from the nearest viable coordinate toward the
        removed coordinate; must lie in ``[0, 1]``.
    passes : TrimmingPasses, default=TrimmingPasses.FULL
        Controls whether viable-anchor passes are omitted, reduced, or full.

    Returns
    -------
    box : Box
        Best trimmed candidate.
    measure : float
        Measure reported for that candidate.

    Raises
    ------
    ValueError
        If array shapes, indices, or ``slack`` are invalid.
    """

    points = np.asarray(samples, dtype=float)
    raw_viable = np.asarray(is_viable)
    raw_order = np.asarray(order)
    if not np.all(np.isfinite(points)):
        raise ValueError("samples must be finite")
    if not np.all(np.isin(raw_viable, [False, True])):
        raise ValueError("is_viable must contain Boolean or binary entries")
    if raw_order.size and raw_order.dtype.kind not in "iu":
        raise ValueError("order must contain integer sample indices")
    viable = np.asarray(raw_viable, dtype=bool)
    removal = np.asarray(raw_order, dtype=int)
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
    candidate_box: Box | None = None,
    *,
    slack: float = 0.5,
) -> Box:
    """Remove unsupported box edges without losing retained samples.

    Parameters
    ----------
    samples : array-like, shape (n_samples, n_variables)
        Points used to establish support for each boundary.
    is_keep : array-like of bool, shape (n_samples,)
        Retained/useful sample mask.
    order : array-like of int
        Zero-based candidate-removal order.
    candidate_box : Box, optional
        Box to make lean.  If omitted, the relaxed bounding box of the
        retained samples is used.
    slack : float, default=0.5
        Boundary interpolation fraction, consistent with :func:`trim_box`.

    Returns
    -------
    Box
        Leaned box containing exactly the same retained in-box samples.

    Raises
    ------
    ValueError
        If ``candidate_box`` is omitted and no sample is retained.
    """

    points = np.asarray(samples, dtype=float)
    keep = np.asarray(is_keep, dtype=bool)
    removal = np.asarray(order, dtype=int).reshape(-1)
    lean = candidate_box if candidate_box is not None else bounding_boxes(points, keep)[1]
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
                    coordinate >= remove_value if boundary == 0 else coordinate <= remove_value
                )
                candidates = coordinate[inside & remaining & keep]
                closest = (
                    float(np.min(candidates))
                    if boundary == 0 and candidates.size
                    else float(np.max(candidates))
                    if boundary == 1 and candidates.size
                    else float(remove_value)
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
    """Return the direct purity-to-target growth multiplier.

    Parameters
    ----------
    purity : float
        Observed acceptable fraction.
    target_purity : float
        Desired acceptable fraction.

    Returns
    -------
    float
        Ratio ``purity / target_purity``.  Validation and clipping belong to
        the optimization orchestrator.
    """

    return float(np.divide(purity, target_purity))


def _growth_rate_adaptation_fallback(purity: float, target_purity: float) -> float:
    """Return the dimension-independent adaptation used for infinite ratios."""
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
    """Compute a volume-model growth multiplier.

    Parameters
    ----------
    purity, target_purity : float
        Observed and desired acceptable fractions.
    dimension : int
        Number of design variables.
    acceptable_fraction_of_increase : float
        Estimated acceptable fraction of the volume added by the last growth.
    minimum_growth_exponent : float, default=1.0
        Lower endpoint used to interpolate the effective dimensional exponent.

    Returns
    -------
    float
        Multiplicative growth-rate adjustment.  A nonfinite added-volume
        fraction selects the dimension-independent fallback.
    """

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
    """Compute the conservative rejected-volume growth multiplier.

    The conservative expression depends only on rejected volume and
    therefore does not include the observed-to-target purity ratio in its
    numerator, unlike :func:`growth_rate_adaptation_volume`.

    Parameters
    ----------
    purity, target_purity : float
        Observed and desired acceptable fractions.
    dimension : int
        Number of design variables.
    acceptable_fraction_of_increase : float
        Estimated acceptable fraction of the volume added by the last growth.
    minimum_growth_exponent : float, default=1.0
        Lower endpoint used to interpolate the effective dimensional exponent.

    Returns
    -------
    float
        Multiplicative growth-rate adjustment.  A nonfinite added-volume
        fraction selects the dimension-independent fallback.
    """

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
    """Adapt and clip a growth rate according to the configured policy."""
    if purity >= 1 and options.do_not_adapt_on_full_purity:
        return rate
    clipped = float(
        np.clip(
            purity, options.minimum_purity_for_adaptation, options.maximum_purity_for_adaptation
        )
    )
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
    """Build an immutable iteration record honoring all retention flags."""
    count = samples.shape[0]
    purity = float(np.count_nonzero(labels.is_acceptable) / count) if count else 0.0
    return BoxIterationRecord(
        phase=phase,
        growth_rate=rate,
        number_evaluated_samples=count,
        number_good_designs=int(np.count_nonzero(labels.is_good_performance)),
        number_physically_feasible_designs=int(np.count_nonzero(labels.is_physically_feasible)),
        number_acceptable_and_useful_designs=int(np.count_nonzero(labels.is_acceptable_and_useful)),
        number_acceptable_designs=int(np.count_nonzero(labels.is_acceptable)),
        number_useful_designs=int(np.count_nonzero(labels.is_useful)),
        measure_before_trim=measure_before,
        measure_after_trim=measure_after,
        purity=purity,
        evaluated_samples=(
            samples.copy() if options.save_evaluated_samples or options.save_samples else None
        ),
        evaluation=evaluation_data if options.save_evaluation else None,
        labels=labels if options.save_labels else None,
        evaluation_output=(
            evaluation_data.metadata
            if options.save_evaluation_output or options.save_evaluation
            else None
        ),
        design_score=(
            labels.score.copy() if options.save_design_score or options.save_labels else None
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
            labels.is_useful.copy() if options.save_is_useful or options.save_labels else None
        ),
        timings=timings,
        box_before_trim=(
            before if options.save_candidate_box_before_trim or options.save_spaces else None
        ),
        box_after_trim=(
            after if options.save_candidate_box_after_trim or options.save_spaces else None
        ),
        interval_size_before_trim=before.lengths.copy(),
        interval_size_after_trim=after.lengths.copy(),
    )


def _trim_box_candidate(
    samples: FloatArray,
    labels: DesignLabels,
    before: Box,
    current: Box,
    current_measure: float,
    rollback: bool,
    options: BoxSsoOptions,
    rng: np.random.Generator,
    measure: BoxMeasure,
    orderer: Callable[..., np.ndarray],
    trimmer: Callable[..., tuple[Box, float]],
) -> tuple[Box, float]:
    """Apply configured trimming and optional per-iteration leanness."""

    if rollback:
        return current, current_measure
    order = orderer(
        ~labels.is_acceptable,
        labels.score,
        mode=options.trimming_order,
        rng=rng,
    )
    after, measure_after = trimmer(
        samples,
        labels.is_acceptable,
        order,
        before,
        measure=measure,
        slack=options.trimming_slack,
        passes=options.trimming_passes,
    )
    if (
        not isinstance(after, Box)
        or after.dimension != before.dimension
        or np.any(after.lower < before.lower)
        or np.any(after.upper > before.upper)
    ):
        raise ValueError("trimmer candidate must be contained within the input box")
    if not np.isfinite(measure_after) or measure_after < 0:
        raise ValueError("trimmer measure must be finite and nonnegative")
    if options.apply_leanness is not LeannessPolicy.ALWAYS:
        return after, float(measure_after)
    lean_order = orderer(
        ~labels.is_useful,
        labels.score,
        mode=TrimmingOrderMode.LOW_TO_HIGH,
        rng=rng,
    )
    after = make_box_lean(
        samples,
        labels.is_useful,
        lean_order,
        after,
        slack=options.trimming_slack,
    )
    inside = after.classify(samples)[0]
    inside_count = int(np.count_nonzero(inside))
    useful_fraction = (
        np.count_nonzero(inside & labels.is_useful) / inside_count if inside_count else 0.0
    )
    return after, float(measure(after, useful_fraction))


def _box_iteration_converged(
    phase: OptimizationPhase,
    current_measure: float,
    measure_after: float,
    purity: float,
    options: BoxSsoOptions,
) -> bool:
    """Evaluate the configured phase-specific convergence policy."""

    if phase is OptimizationPhase.EXPLORATION:
        if options.fixed_exploration_iterations:
            return False
        denominator = max(abs(measure_after), np.finfo(float).eps)
        return abs(measure_after - current_measure) / denominator < (
            options.exploration_measure_tolerance
        )
    return not options.fixed_consolidation_iterations and (purity >= options.consolidation_purity)


def _end_box_leanness(
    current: Box,
    last_data: tuple[FloatArray, DesignLabels] | None,
    invalid_consolidation_sample: bool,
    options: BoxSsoOptions,
    rng: np.random.Generator,
    orderer: Callable[..., np.ndarray],
) -> Box:
    """Apply the optional final leanness pass when the last sample is valid."""

    if (
        options.apply_leanness not in (LeannessPolicy.ALWAYS, LeannessPolicy.END_ONLY)
        or invalid_consolidation_sample
        or last_data is None
    ):
        return current
    samples, labels = last_data
    lean_order = orderer(
        ~labels.is_useful,
        labels.score,
        mode=TrimmingOrderMode.LOW_TO_HIGH,
        rng=rng,
    )
    return make_box_lean(
        samples,
        labels.is_useful,
        lean_order,
        current,
        slack=options.trimming_slack,
    )


def optimize_box(
    evaluator: DesignEvaluator | Callable[[FloatArray], object],
    initial_box: Box | object,
    design_space: Box,
    *,
    options: BoxSsoOptions | None = None,
    rng: np.random.Generator | None = None,
) -> BoxOptimizationResult:
    """Approximate a box-shaped solution space by stochastic growth and trimming.

    Parameters
    ----------
    evaluator : DesignEvaluator or callable
        Evaluates a sample-major design matrix and returns a value accepted by
        :func:`designopt.sso.evaluation.coerce_evaluation`.
    initial_box : Box or array-like
        Initial viable design or hyperrectangle.  A point has shape ``(n_variables,)``. A
        shape ``(2, n_variables)`` with lower and upper bounds in the rows.
    design_space : Box
        Outer domain that bounds exploration.
    options : BoxSsoOptions, optional
        Sampling schedules, stopping rules, retention flags, and strategy
        callbacks.  Defaults to :class:`BoxSsoOptions`.
    rng : numpy.random.Generator, optional
        Explicit generator, taking precedence over ``options.random_state``.

    Returns
    -------
    BoxOptimizationResult
        Final ``candidate_box`` together with the reproducibility state and an
        ordered exploration/consolidation trace.

    Raises
    ------
    ValueError
        If bounds or callback outputs have invalid shapes/values, or a strategy
        violates its documented contract.

    Notes
    -----
    Exploration grows before sampling; consolidation samples the current box.
    An iteration with no acceptable, useful, or jointly acceptable/useful
    point rolls back to the previous candidate.  Optional leanness removes
    unsupported boundaries without changing the retained useful sample set.
    """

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
    termination_reason = SsoTerminationReason.ITERATION_LIMIT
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
                    termination_reason = SsoTerminationReason.EVALUATION_LIMIT
                    break
            start = perf_counter()
            samples = np.asarray(sampler(before, requested, generator), dtype=float)
            generate_time = perf_counter() - start
            if samples.shape != (requested, before.dimension) or np.any(~np.isfinite(samples)):
                raise ValueError("sampler returned invalid samples")
            if np.any(samples < before.lower) or np.any(samples > before.upper):
                raise ValueError("sampler samples must lie within candidate bounds")
            start = perf_counter()
            evaluation_data = evaluate(evaluator, samples)
            evaluate_time = perf_counter() - start
            total_evaluations += requested
            start = perf_counter()
            labels = label_evaluation(evaluation_data, config.requirement_space)
            last_leanness_data = (samples, labels)
            label_time = perf_counter() - start
            start = perf_counter()
            acceptable_count = int(np.count_nonzero(labels.is_acceptable))
            useful_count = int(np.count_nonzero(labels.is_useful))
            joint_count = int(np.count_nonzero(labels.is_acceptable_and_useful))
            purity = acceptable_count / requested if requested else 0.0
            useful_fraction = useful_count / requested if requested else 0.0
            count_time = perf_counter() - start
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
            start = perf_counter()
            measure_before = float(measure_fn(before, useful_fraction))
            measure_time = perf_counter() - start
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
            after, measure_after = _trim_box_candidate(
                samples,
                labels,
                before,
                current,
                current_measure,
                rollback,
                config,
                generator,
                measure_fn,
                orderer,
                trimmer,
            )
            trim_time = perf_counter() - start
            start = perf_counter()
            converged = _box_iteration_converged(
                phase,
                current_measure,
                measure_after,
                purity,
                config,
            )
            convergence_time = perf_counter() - start
            timings = IterationTimings(
                adapt_growth_rate=adapt_time,
                grow=grow_time,
                generate=generate_time,
                evaluate=evaluate_time,
                label=label_time,
                count=count_time,
                measure=measure_time,
                trim=trim_time,
                convergence=convergence_time,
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
                    measure_after,
                )
            previous_purity = purity
            previous_grown_measure = measure_before
            if not rollback:
                current, current_measure = after, measure_after
            elif phase is OptimizationPhase.CONSOLIDATION:
                invalid_consolidation_sample = True
            if converged:
                termination_reason = SsoTerminationReason.CONVERGED
                break
            if invalid_consolidation_sample:
                termination_reason = SsoTerminationReason.INVALID_SAMPLE
                break
    if (
        termination_reason is SsoTerminationReason.ITERATION_LIMIT
        and config.maximum_function_evaluations is not None
    ):
        remaining = config.maximum_function_evaluations - total_evaluations
        if remaining < min(
            config.sample_count(OptimizationPhase.EXPLORATION, exploration_iterations),
            config.sample_count(OptimizationPhase.CONSOLIDATION, consolidation_iterations),
        ):
            termination_reason = SsoTerminationReason.EVALUATION_LIMIT
    current = _end_box_leanness(
        current,
        last_leanness_data,
        invalid_consolidation_sample,
        config,
        generator,
        orderer,
    )
    return BoxOptimizationResult(
        initial_design=initial,
        design_space=design_space,
        options=config,
        initial_rng_state=initial_state,
        iterations=tuple(records),
        candidate_box=current,
        termination_reason=termination_reason,
        final_measure=float(measure_fn(current, 1.0)),
    )


def _phase_indices(
    phases: Sequence[OptimizationPhase],
) -> tuple[int | None, int | None, int | None, int | None]:
    """Return zero-based first/last indices of both algorithm phases.

    Parameters
    ----------
    phases : sequence of OptimizationPhase
        Chronological phase of every recorded iteration.

    Returns
    -------
    tuple of (int or None)
        ``(exploration_start, exploration_end, consolidation_start,
        consolidation_end)``; an entry is ``None`` when its phase is absent.
    """
    exploration = [
        index for index, phase in enumerate(phases) if phase is OptimizationPhase.EXPLORATION
    ]
    consolidation = [
        index for index, phase in enumerate(phases) if phase is OptimizationPhase.CONSOLIDATION
    ]
    return (
        exploration[0] if exploration else None,
        exploration[-1] if exploration else None,
        consolidation[0] if consolidation else None,
        consolidation[-1] if consolidation else None,
    )


def _phase_iteration_number(phases: Sequence[OptimizationPhase]) -> IntArray:
    """Return the one-based iteration ordinal restarting at each phase.

    Parameters
    ----------
    phases : sequence of OptimizationPhase
        Chronological phase of every recorded iteration.

    Returns
    -------
    IntArray
        Ordinals with shape ``(n_iterations,)``.
    """
    numbers: list[int] = []
    counters: dict[OptimizationPhase, int] = {}
    for phase in phases:
        counters[phase] = counters.get(phase, 0) + 1
        numbers.append(counters[phase])
    return np.asarray(numbers, dtype=int)


def _change_ratio(values: FloatArray) -> FloatArray:
    """Return each row divided by its predecessor, with a zero predecessor first.

    Parameters
    ----------
    values : FloatArray
        Series with shape ``(n_iterations,)`` or ``(n_iterations, n_columns)``.

    Returns
    -------
    FloatArray
        Ratios of the same shape.  The first entry is ``inf`` for a positive
        value and ``nan`` for a zero value.
    """
    series = np.asarray(values, dtype=float)
    if series.shape[0] == 0:
        return series
    previous = np.concatenate((np.zeros_like(series[:1]), series[:-1]), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(series / previous, dtype=float)


def _stage_times(records: Sequence[SsoIterationRecord], stage: str) -> FloatArray:
    """Return the per-iteration seconds recorded for one timing stage.

    Parameters
    ----------
    records : sequence of SsoIterationRecord
        Chronological iteration records.
    stage : str
        Attribute name on :class:`IterationTimings`.

    Returns
    -------
    FloatArray
        Seconds with shape ``(n_iterations,)``.
    """
    return np.asarray([getattr(item.timings, stage) for item in records], dtype=float)


def postprocess_box(result: BoxOptimizationResult) -> BoxRunMetrics:
    """Convert a box optimization trace into aligned cumulative metrics.

    Parameters
    ----------
    result : BoxOptimizationResult
        Completed box optimization result.

    Returns
    -------
    BoxRunMetrics
        Series aligned by iteration.  Measures are normalized by the design
        space evaluated with the configured measure callback; a zero-measure
        design space yields zeros.  Interval sizes are normalized by the
        design-space side lengths.  Times are in seconds.

    Notes
    -----
    Change ratios divide each iteration by its predecessor with a zero
    predecessor for the first iteration, so the leading entry is ``inf`` (or
    ``nan`` for a zero measure).
    """

    records = result.iterations
    phases = tuple(item.phase for item in records)
    options = result.options
    configured = options.measure if isinstance(options, BoxSsoOptions) else None
    measure_fn = box_measure_volume if configured is None else configured
    evaluations = np.asarray([item.number_evaluated_samples for item in records], dtype=int)
    before = np.asarray([item.measure_before_trim for item in records], dtype=float)
    after = np.asarray([item.measure_after_trim for item in records], dtype=float)
    full = float(measure_fn(result.design_space, 1.0))
    normalized_before = np.divide(before, full, out=np.zeros_like(before), where=full != 0)
    normalized_after = np.divide(after, full, out=np.zeros_like(after), where=full != 0)
    design_space_intervals = result.design_space.lengths
    dimension = design_space_intervals.size
    interval_before = (
        np.stack([item.interval_size_before_trim for item in records], axis=0)
        if records
        else np.empty((0, dimension), dtype=float)
    )
    interval_after = (
        np.stack([item.interval_size_after_trim for item in records], axis=0)
        if records
        else np.empty((0, dimension), dtype=float)
    )
    scale = np.where(design_space_intervals != 0.0, design_space_intervals, 1.0)
    exploration_start, exploration_end, consolidation_start, consolidation_end = _phase_indices(
        phases
    )
    times = _stage_times(records, "total")
    return BoxRunMetrics(
        phase=phases,
        evaluations=evaluations,
        cumulative_evaluations=np.cumsum(evaluations),
        purity=np.asarray([item.purity for item in records], dtype=float),
        measure_before_trim=before,
        measure_after_trim=after,
        normalized_measure=normalized_after,
        growth_rate=np.asarray([item.growth_rate for item in records], dtype=float),
        cumulative_time=np.cumsum(times),
        index_exploration_start=exploration_start,
        index_exploration_end=exploration_end,
        index_consolidation_start=consolidation_start,
        index_consolidation_end=consolidation_end,
        is_using_requirement_spaces=bool(
            np.any(
                np.asarray([item.number_useful_designs for item in records], dtype=int)
                != evaluations
            )
        ),
        phase_iteration_number=_phase_iteration_number(phases),
        number_good_designs=np.asarray([item.number_good_designs for item in records], dtype=int),
        number_physically_feasible_designs=np.asarray(
            [item.number_physically_feasible_designs for item in records], dtype=int
        ),
        number_acceptable_designs=np.asarray(
            [item.number_acceptable_designs for item in records], dtype=int
        ),
        number_useful_designs=np.asarray(
            [item.number_useful_designs for item in records], dtype=int
        ),
        number_acceptable_and_useful_designs=np.asarray(
            [item.number_acceptable_and_useful_designs for item in records], dtype=int
        ),
        normalized_measure_before_trim=normalized_before,
        interval_size_before_trim=interval_before,
        normalized_interval_size_before_trim=interval_before / scale,
        interval_size_after_trim=interval_after,
        normalized_interval_size_after_trim=interval_after / scale,
        ratio_measure_change_before_trim=_change_ratio(before),
        ratio_measure_change_after_trim=_change_ratio(after),
        ratio_interval_size_change_before_trim=_change_ratio(interval_before),
        ratio_interval_size_change_after_trim=_change_ratio(interval_after),
        time_elapsed_adapt_growth_rate=_stage_times(records, "adapt_growth_rate"),
        time_elapsed_grow=_stage_times(records, "grow"),
        time_elapsed_generate=_stage_times(records, "generate"),
        time_elapsed_evaluate=_stage_times(records, "evaluate"),
        time_elapsed_label=_stage_times(records, "label"),
        time_elapsed_count=_stage_times(records, "count"),
        time_elapsed_measure=_stage_times(records, "measure"),
        time_elapsed_trim=_stage_times(records, "trim"),
        time_elapsed_convergence=_stage_times(records, "convergence"),
        time_elapsed_iteration=times,
    )
