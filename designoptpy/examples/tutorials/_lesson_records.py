# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Shared reference comparisons and results-file records of the tutorial lessons.

This private module is not a lesson: its name starts with an underscore, so the script
discovery skips it. The lessons import it to print one reference comparison table and to
build the plain JSON-shaped values that ``designoptpy.core.io.write_run_results`` writes into
``Results.json``.

A reference comparison sets a computed region beside the largest good region of the same
shape, when the problem has such an analytic reference. Without physical feasibility
requirements, the acceptable designs are the good designs. Then a ratio above one of an exact
volume, such as a box volume, proves that the region holds bad designs. A larger region is
therefore not a better region. A Monte Carlo volume estimate, such as the measure of a planar
component region, has sampling error. Its ratio can exceed one although the region holds
only good designs, so such a ratio alone proves nothing.
Sampled purity is the fraction of acceptable designs among new uniform validation designs in
the region. It is a Monte Carlo estimate with the standard error ``sqrt(p * (1 - p) / n)``,
at most 0.005 for 10000 designs. A purity of one does not prove that every design in the
region is acceptable.

The record builders return only Booleans, integers, floats, text, ``None``, lists, and
dictionaries. Unavailable values stay ``None`` and never become zero; the writer turns them
into the tag ``{"state": "unavailable"}``. Values without a good or bad meaning keep their
library values.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np

from designoptpy.core.arrays import BoolArray
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunResultsValue
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    BoxOptimizationResult,
    BoxRunMetrics,
    CandidateRegion,
    ComponentOptimizationResult,
    DescriptiveStatistics,
    postprocess_box,
    postprocess_components,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceComparison:
    """One row of a reference comparison table.

    Attributes
    ----------
    name : str
        Region label, for example ``"Sphere box (3 variables)"``.
    volume : float or None
        Nonnegative measure of the region: a volume, or an area in two variables.
        ``None`` when unavailable.
    reference_volume : float or None
        Positive measure of the largest good region of the same shape, or ``None`` when the
        problem has no analytic reference.
    volume_ratio : float or None
        ``volume / reference_volume``, or ``None`` when either is unavailable.
    purity : float or None
        Fraction of acceptable validation designs, in ``[0, 1]``, or ``None`` when no
        validation design was evaluated.
    validation_sample_count : int
        Requested number of validation designs.
    useful_fraction : float or None, default=None
        Fraction of useful validation designs, in ``[0, 1]``, when the lesson labels
        usefulness, otherwise ``None``.
    """

    name: str
    volume: float | None
    reference_volume: float | None
    volume_ratio: float | None
    purity: float | None
    validation_sample_count: int
    useful_fraction: float | None = None


def reference_comparison(
    name: str,
    *,
    volume: float | None,
    reference_volume: float | None,
    labels: BoolArray,
    validation_sample_count: int,
    useful: BoolArray | None = None,
) -> ReferenceComparison:
    """Return one comparison row from a region measure, a reference, and validation labels.

    Parameters
    ----------
    name : str
        Region label of the row.
    volume : float or None
        Finite, nonnegative region measure, or ``None`` when unavailable.
    reference_volume : float or None
        Finite, positive analytic reference measure, or ``None`` without a reference.
    labels : BoolArray, shape (n,)
        Acceptance label of each evaluated validation design, with
        ``n <= validation_sample_count``. An empty array gives the purity ``None``.
    validation_sample_count : int
        Nonnegative requested number of validation designs.
    useful : BoolArray, shape (n,), optional
        Usefulness label of each evaluated validation design, aligned with ``labels``.

    Returns
    -------
    ReferenceComparison
        The row. ``volume_ratio`` is ``volume / reference_volume`` when both are available,
        ``purity`` the mean of ``labels``, and ``useful_fraction`` the mean of ``useful``.

    Raises
    ------
    TypeError
        If ``labels`` or ``useful`` is not a Boolean array, or the count is not an integer.
    ValueError
        If ``volume`` is negative or not finite, ``reference_volume`` is not positive and
        finite, ``labels`` is not one-dimensional or holds more labels than
        ``validation_sample_count``, or ``useful`` differs from ``labels`` in size.

    Notes
    -----
    A missing value stays ``None``. A ratio or a purity is never invented for missing
    evidence, and zero never stands for unavailable.
    """
    count = validate_integer(validation_sample_count, "validation_sample_count", minimum=0)
    if volume is not None and (not math.isfinite(volume) or volume < 0.0):
        raise ValueError(f"volume must be finite and nonnegative; received {volume}")
    if reference_volume is not None and (
        not math.isfinite(reference_volume) or reference_volume <= 0.0
    ):
        raise ValueError(
            f"reference_volume must be finite and positive; received {reference_volume}"
        )
    acceptance = np.asarray(labels)
    if acceptance.dtype != np.bool_:
        raise TypeError("labels must be a Boolean array")
    if acceptance.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if acceptance.size > count:
        raise ValueError(
            f"labels hold {acceptance.size} designs, more than validation_sample_count {count}"
        )
    useful_fraction = None
    if useful is not None:
        usefulness = np.asarray(useful)
        if usefulness.dtype != np.bool_:
            raise TypeError("useful must be a Boolean array")
        if usefulness.shape != acceptance.shape:
            raise ValueError("useful must hold one label per validation design")
        useful_fraction = float(np.mean(usefulness)) if usefulness.size else None
    return ReferenceComparison(
        name=name,
        volume=None if volume is None else float(volume),
        reference_volume=None if reference_volume is None else float(reference_volume),
        volume_ratio=(
            None if volume is None or reference_volume is None else volume / reference_volume
        ),
        purity=float(np.mean(acceptance)) if acceptance.size else None,
        validation_sample_count=count,
        useful_fraction=useful_fraction,
    )


def print_reference_comparisons(rows: Sequence[ReferenceComparison]) -> None:
    """Print the reference comparison table of the rows.

    The table has the columns Region, Volume, Reference, Ratio, and Purity. Volume and
    reference use four significant digits (``%.4g``), the ratio three decimals, and the purity
    four decimals. A row without a reference prints ``none`` for the reference and ``-`` for
    the ratio; an unavailable volume or purity prints ``-``. Two lines that explain the ratio
    follow only when at least one row has a reference. They state that a ratio above 1 proves
    bad designs only for an exact volume, because a Monte Carlo volume estimate can exceed the
    reference by sampling error alone. A blank line comes before and after the table.

    Parameters
    ----------
    rows : Sequence[ReferenceComparison]
        Nonempty rows that share one ``validation_sample_count``.

    Returns
    -------
    None
        The function prints the table with ``print(..., flush=True)``.

    Raises
    ------
    ValueError
        If ``rows`` is empty or the rows hold different validation sample counts, because the
        header states one count.
    """
    if not rows:
        raise ValueError("rows must not be empty")
    counts = {row.validation_sample_count for row in rows}
    if len(counts) != 1:
        raise ValueError("rows must share one validation_sample_count")
    (count,) = counts
    print(flush=True)
    print(
        f"Size and sampled purity of the result ({count} uniform validation samples per region)",
        flush=True,
    )
    # Columns: region name left-aligned in 28 characters, then right-aligned values.
    print(
        f"  {'Region':<28} {'Volume':>10} {'Reference':>10} {'Ratio':>8} {'Purity':>8}",
        flush=True,
    )
    for row in rows:
        volume = "-" if row.volume is None else f"{row.volume:.4g}"
        reference = "none" if row.reference_volume is None else f"{row.reference_volume:.4g}"
        ratio = "-" if row.volume_ratio is None else f"{row.volume_ratio:.3f}"
        purity = "-" if row.purity is None else f"{row.purity:.4f}"
        print(
            f"  {row.name:<28} {volume:>10} {reference:>10} {ratio:>8} {purity:>8}",
            flush=True,
        )
    if any(row.reference_volume is not None for row in rows):
        print(
            "  Ratio is the volume divided by the analytical reference volume. For an exact "
            "volume, a ratio above 1 means that the region contains bad designs, even when its "
            "sampled purity is close to 1.",
            flush=True,
        )
        print(
            "  A Monte Carlo volume estimate has sampling error, so its ratio can exceed 1 "
            "although the region holds only good designs.",
            flush=True,
        )
    print(flush=True)


def seed_record(rng: np.random.Generator | int | None) -> int | None:
    """Return the integer seed of a lesson for the results file, or ``None``.

    Parameters
    ----------
    rng : numpy.random.Generator, int, or None
        The ``rng`` argument of a lesson.

    Returns
    -------
    int or None
        ``rng`` as an integer when it is a Python or NumPy integer, otherwise ``None``: a
        generator or fresh entropy has no seed that the file could record.
    """
    if isinstance(rng, (int, np.integer)) and not isinstance(rng, (bool, np.bool_)):
        return int(rng)
    return None


def _optional_measure(value: float | None) -> float | None:
    """Return a finite measure as a float, and ``None`` for a missing or nonfinite measure.

    Parameters
    ----------
    value : float or None
        Measure of a region or an iteration, possibly NaN.

    Returns
    -------
    float or None
        ``float(value)`` when it is finite, otherwise ``None`` (unavailable).
    """
    return None if value is None or not math.isfinite(value) else float(value)


def bounds_record(box: Box) -> dict[str, RunResultsValue]:
    """Return the bounds of a box as a results-file record.

    Parameters
    ----------
    box : Box
        Box with finite or infinite bounds.

    Returns
    -------
    dict[str, RunResultsValue]
        ``{"lower": [...], "upper": [...]}`` with one float per variable.
    """
    return {
        "lower": [float(value) for value in box.lower],
        "upper": [float(value) for value in box.upper],
    }


def _history_record(metrics: BoxRunMetrics) -> dict[str, RunResultsValue]:
    """Return the per-iteration history of a search as a results-file record.

    Parameters
    ----------
    metrics : BoxRunMetrics
        Metrics of a box search, or of a component search (a subclass).

    Returns
    -------
    dict[str, RunResultsValue]
        Lists with one entry per iteration: ``phase`` (``"exploration"`` or
        ``"consolidation"``), ``evaluations`` (evaluated rows), ``purity`` (acceptable
        fraction of the evaluated rows before trimming), ``measure_before_trim``, and
        ``measure_after_trim``. A NaN measure is ``None`` (unavailable).
    """
    return {
        "phase": [phase.value for phase in metrics.phase],
        "evaluations": [int(value) for value in metrics.evaluations],
        "purity": [float(value) for value in metrics.purity],
        "measure_before_trim": [
            _optional_measure(float(value)) for value in metrics.measure_before_trim
        ],
        "measure_after_trim": [
            _optional_measure(float(value)) for value in metrics.measure_after_trim
        ],
    }


def _evaluated_rows(metrics: BoxRunMetrics) -> int:
    """Return the evaluated rows of a whole search.

    Parameters
    ----------
    metrics : BoxRunMetrics
        Metrics of a box or component search.

    Returns
    -------
    int
        Last entry of ``cumulative_evaluations``, or 0 without iterations.
    """
    cumulative = metrics.cumulative_evaluations
    return int(cumulative[-1]) if cumulative.size else 0


def box_search_record(result: BoxOptimizationResult) -> dict[str, RunResultsValue]:
    """Return the search record of a box search for the results file.

    Parameters
    ----------
    result : BoxOptimizationResult
        Completed box search. Its history comes from ``postprocess_box``.

    Returns
    -------
    dict[str, RunResultsValue]
        ``termination_reason`` and ``termination_reasons`` (text values), ``iterations``
        (count), ``evaluated_rows`` (count), ``final_measure`` (``None`` when unavailable),
        ``box`` (:func:`bounds_record` of the returned box), and ``history`` (per-iteration
        lists: ``phase``, ``evaluations``, ``purity``, ``measure_before_trim``,
        ``measure_after_trim``).
    """
    metrics = postprocess_box(result)
    return {
        "termination_reason": result.termination_reason.value,
        "termination_reasons": [reason.value for reason in result.termination_reasons],
        "iterations": len(result.iterations),
        "evaluated_rows": _evaluated_rows(metrics),
        "final_measure": _optional_measure(result.final_measure),
        "box": bounds_record(result.candidate_box),
        "history": _history_record(metrics),
    }


def component_measures(result: ComponentOptimizationResult) -> tuple[float | None, ...]:
    """Return the measure of each returned component region, in layout order.

    Parameters
    ----------
    result : ComponentOptimizationResult
        Completed component search.

    Returns
    -------
    tuple of float or None
        One measure per component: the values of ``final_component_measure`` when all exist,
        otherwise the estimate of ``final_measure_estimates`` or the region's own
        ``measure``. ``None`` marks an unavailable measure.

    Notes
    -----
    The run estimates the Monte Carlo measure of component ``i`` with the seed
    ``measure_options.seed + i``, so the estimates of different components are independent,
    and their product is ``result.final_measure``. The ``measure`` property of a region always
    uses one fixed seed, so for a component after the first it can differ from the run's value
    within the sampling error. The run's values are therefore used whenever they exist.
    """
    if result.final_component_measure is not None:
        return tuple(_optional_measure(float(value)) for value in result.final_component_measure)
    measures: list[float | None] = []
    for index, item in enumerate(result.candidate_regions):
        region = cast(CandidateRegion, item)
        estimate = (
            result.final_measure_estimates[index]
            if index < len(result.final_measure_estimates)
            else None
        )
        measures.append(_optional_measure(region.measure if estimate is None else estimate.value))
    return tuple(measures)


def component_search_record(result: ComponentOptimizationResult) -> dict[str, RunResultsValue]:
    """Return the search record of a component search for the results file.

    Parameters
    ----------
    result : ComponentOptimizationResult
        Completed component search. Its history comes from ``postprocess_components``.

    Returns
    -------
    dict[str, RunResultsValue]
        The keys of :func:`box_search_record` without ``box``, plus ``component_indices``
        (zero-based design-variable indices of each component, for example ``[[0, 2], [1]]``)
        and ``component_measures`` (:func:`component_measures`, ``None`` when unavailable).
    """
    metrics = postprocess_components(result)
    return {
        "termination_reason": result.termination_reason.value,
        "termination_reasons": [reason.value for reason in result.termination_reasons],
        "iterations": len(result.iterations),
        "evaluated_rows": _evaluated_rows(metrics),
        "final_measure": _optional_measure(result.final_measure),
        "component_indices": [
            [int(index) for index in indices] for indices in result.component_indices
        ],
        "component_measures": list(component_measures(result)),
        "history": _history_record(metrics),
    }


def comparison_record(row: ReferenceComparison) -> dict[str, RunResultsValue]:
    """Return one comparison row as a results-file record.

    Parameters
    ----------
    row : ReferenceComparison
        Comparison row.

    Returns
    -------
    dict[str, RunResultsValue]
        The fields ``name``, ``volume``, ``reference_volume``, ``volume_ratio``, ``purity``,
        and ``validation_sample_count`` as keys, and ``useful_fraction`` only when it is not
        ``None``. Unavailable values stay ``None``.
    """
    record: dict[str, RunResultsValue] = {
        "name": row.name,
        "volume": row.volume,
        "reference_volume": row.reference_volume,
        "volume_ratio": row.volume_ratio,
        "purity": row.purity,
        "validation_sample_count": row.validation_sample_count,
    }
    if row.useful_fraction is not None:
        record["useful_fraction"] = row.useful_fraction
    return record


def statistics_record(statistics: DescriptiveStatistics) -> dict[str, RunResultsValue]:
    """Return replicate statistics as a results-file record.

    Parameters
    ----------
    statistics : DescriptiveStatistics
        Statistics from ``descriptive_statistics`` or ``paired_difference_statistics``.

    Returns
    -------
    dict[str, RunResultsValue]
        The keys ``count``, ``missing``, ``mean``, ``sample_variance``, ``standard_error``,
        ``minimum``, and ``maximum``. Unavailable estimates stay ``None``.
    """
    return {
        "count": statistics.count,
        "missing": statistics.missing,
        "mean": statistics.mean,
        "sample_variance": statistics.sample_variance,
        "standard_error": statistics.standard_error,
        "minimum": statistics.minimum,
        "maximum": statistics.maximum,
    }
