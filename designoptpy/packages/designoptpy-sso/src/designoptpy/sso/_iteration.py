# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Retain iteration data and assemble metrics for solution space optimization (SSO).

Saved iteration records copy retained arrays. Disabled fields remain None.
Metric helpers align phase indices, measures, counts, and elapsed seconds with those records.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from designoptpy.core import DesignEvaluation
from designoptpy.core.arrays import FloatArray, IntArray

from .models import CommonSsoOptions, DesignLabels, OptimizationPhase, SsoIterationRecord


def _retained_fields(
    samples: FloatArray,
    evaluation_data: DesignEvaluation,
    labels: DesignLabels,
    options: CommonSsoOptions,
) -> dict[str, Any]:
    """Select retained arrays and metadata for a read-only iteration record.

    Each retention flag of ``options`` fills one record field. ``save_evaluation`` retains the
    complete evaluation and also fills ``evaluation_metadata``. Disabled fields remain ``None``.

    The receiving record copies selected arrays so later caller edits cannot change saved data.
    These are defensive copies; the constructor creates them.

    Parameters
    ----------
    samples : FloatArray
        Evaluated designs of the iteration, one per row.
    evaluation_data : DesignEvaluation
        Deficits and evaluator output aligned with ``samples``.
    labels : DesignLabels
        Scores and labels aligned with ``samples``.
    options : CommonSsoOptions
        Retention flags of the run.

    Returns
    -------
    dict of str to object
        Keyword arguments for the retained fields of an iteration record.
    """
    return dict(
        evaluated_samples=samples if options.save_evaluated_samples else None,
        evaluation=evaluation_data if options.save_evaluation else None,
        evaluation_metadata=(
            evaluation_data.metadata
            if options.save_evaluation_metadata or options.save_evaluation
            else None
        ),
        design_score=labels.score if options.save_design_score else None,
        is_good_performance=(
            labels.is_good_performance if options.save_is_good_performance else None
        ),
        is_physically_feasible=(
            labels.is_physically_feasible if options.save_is_physically_feasible else None
        ),
        is_acceptable=labels.is_acceptable if options.save_is_acceptable else None,
        is_useful=labels.is_useful if options.save_is_useful else None,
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
    """Return each row divided by its predecessor, or NaN where the ratio is undefined.

    The predecessor of the first row is zero. The function divides elementwise and sets NaN
    where the predecessor is zero, NaN, or infinite, and where the quotient is not finite.
    Every other entry is the quotient.

    Parameters
    ----------
    values : FloatArray
        Series with shape ``(n_iterations,)`` or ``(n_iterations, n_columns)``.

    Returns
    -------
    FloatArray
        Ratios of the same shape. The first row is NaN, because it has no predecessor.

    Notes
    -----
    A ratio compares two measured values. A zero or nonfinite predecessor gives no finite
    reference, so the ratio is undefined. NaN marks that state; ``+inf`` would read as a
    measured, unbounded growth in ratio plots.
    """
    series = np.asarray(values, dtype=float)
    if series.shape[0] == 0:
        return series
    previous = np.concatenate((np.zeros_like(series[:1]), series[:-1]), axis=0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        quotient = series / previous
    defined = (previous != 0.0) & np.isfinite(previous) & np.isfinite(quotient)
    return np.where(defined, quotient, np.nan)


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
        Seconds with shape ``(n_iterations,)``. An iteration that did not run the stage
        (``None``) gives NaN in its row, so every row keeps its iteration position. A recorded
        ``0.0`` stays ``0.0``.
    """
    values = (getattr(item.timings, stage) for item in records)
    return np.asarray([np.nan if value is None else value for value in values], dtype=float)


def _common_metric_fields(
    records: Sequence[SsoIterationRecord],
    full_measure: float | None,
) -> dict[str, Any]:
    """Assemble phase, count, measure, and timing series shared by both solvers.

    ``full_measure`` is the caller's domain measure. Zero-measure domains
    normalize to NaN. An unavailable domain measure makes the normalized series ``None``, so a
    summary failure does not discard a completed run. Each change ratio starts with NaN, and it
    is NaN after a zero or nonfinite predecessor; see :func:`_change_ratio`.
    Geometry-specific and padding series remain with the caller.

    Parameters
    ----------
    records : Sequence[SsoIterationRecord]
        Chronological iteration records of one run.
    full_measure : float or None
        Finite nonnegative measure of the design space, or ``None`` when it is unavailable.

    Returns
    -------
    dict[str, Any]
        Keyword arguments of the run-metrics record. They hold phase labels and indices,
        counts, cumulative evaluations, purity, raw and normalized measures, change ratios,
        growth rates, and per-stage and cumulative times. Every series has one entry per
        record.
    """
    phases = tuple(item.phase for item in records)
    evaluations = np.asarray([item.number_evaluated_samples for item in records], dtype=int)
    useful = np.asarray([item.number_useful_designs for item in records], dtype=int)
    before = np.asarray([item.measure_before_trim for item in records], dtype=float)
    after = np.asarray([item.measure_after_trim for item in records], dtype=float)
    exploration_start, exploration_end, consolidation_start, consolidation_end = _phase_indices(
        phases
    )
    times = _stage_times(records, "total")
    return dict(
        phase=phases,
        evaluations=evaluations,
        cumulative_evaluations=np.cumsum(evaluations),
        purity=np.asarray([item.purity for item in records], dtype=float),
        measure_before_trim=before,
        measure_after_trim=after,
        normalized_measure=(
            None
            if full_measure is None
            else np.divide(
                after, full_measure, out=np.full_like(after, np.nan), where=full_measure != 0
            )
        ),
        normalized_measure_before_trim=(
            None
            if full_measure is None
            else np.divide(
                before, full_measure, out=np.full_like(before, np.nan), where=full_measure != 0
            )
        ),
        growth_rate=np.asarray([item.growth_rate for item in records], dtype=float),
        cumulative_time=np.cumsum(times),
        index_exploration_start=exploration_start,
        index_exploration_end=exploration_end,
        index_consolidation_start=consolidation_start,
        index_consolidation_end=consolidation_end,
        is_using_requirement_spaces=bool(np.any(useful != evaluations)),
        phase_iteration_number=_phase_iteration_number(phases),
        number_good_designs=np.asarray([item.number_good_designs for item in records], dtype=int),
        number_physically_feasible_designs=np.asarray(
            [item.number_physically_feasible_designs for item in records], dtype=int
        ),
        number_acceptable_designs=np.asarray(
            [item.number_acceptable_designs for item in records], dtype=int
        ),
        number_useful_designs=useful,
        number_acceptable_and_useful_designs=np.asarray(
            [item.number_acceptable_and_useful_designs for item in records], dtype=int
        ),
        ratio_measure_change_before_trim=_change_ratio(before),
        ratio_measure_change_after_trim=_change_ratio(after),
        time_elapsed_adapt_growth_rate=_stage_times(records, "adapt_growth_rate"),
        time_elapsed_grow=_stage_times(records, "grow"),
        time_elapsed_generate=_stage_times(records, "generate"),
        time_elapsed_evaluate=_stage_times(records, "evaluate"),
        time_elapsed_label=_stage_times(records, "label"),
        time_elapsed_count=_stage_times(records, "count"),
        time_elapsed_measure=_stage_times(records, "measure"),
        time_elapsed_trimming_order=_stage_times(records, "trimming_order"),
        time_elapsed_trim=_stage_times(records, "trim"),
        time_elapsed_leanness=_stage_times(records, "leanness"),
        time_elapsed_convergence=_stage_times(records, "convergence"),
        time_elapsed_iteration=times,
    )
