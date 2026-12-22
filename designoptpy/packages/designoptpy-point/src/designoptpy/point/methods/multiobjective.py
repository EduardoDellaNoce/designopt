# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Reference directions, normalization, scalarization and hypervolume for minimization.

A design dominates another when it is no worse in every objective and better by more than
the tolerance in at least one. A nondominated design has no dominating design among the
sampled rows. The nondominated designs form the sample Pareto front.

Das and Dennis place reference directions on a simplex. Each direction divides a fixed
number of equal parts among the objectives. An inner layer moves a second lattice toward
the center to cover the simplex interior.

Wierzbicki's achievement scalarizing function measures the largest scaled shortfall from
an aspiration point. A positive augmentation also rewards improvements in other objectives.
Deb and Jain use the unaugmented function to find an extreme point near each objective axis.
The ideal point is the origin after translation. If the extreme rows form the matrix E,
the hyperplane through them satisfies E c = 1. Its axis intercepts are the reciprocals of c.
Dividing each objective by its intercept puts the extreme points on a common simplex.
Degenerate fronts need a fallback. We use the observed front and population ranges as in
Blank, Deb and Roy (2019), "Investigating the Normalization Procedure of NSGA-III", Algorithm 3.
All estimates use the supplied rows alone. They cannot establish optimality.

The hypervolume of an archive is the measure of the objective-space region that the archive
dominates up to a reference point. It grows when the archive moves toward smaller objectives or
covers more of the front, so a hypervolume target is a checkable success criterion.
:func:`pareto_hypervolume` computes it exactly, without sampling. One objective gives the largest
distance to the reference point, and two objectives give a sum of rectangles (a sweep). Three or
more objectives use hypervolume by slicing objectives (HSO): the region is cut into slices along
the last objective, and each cross-section is the hypervolume of the rows that reach the slice.
Its work grows like ``n**(m - 1) * log(n)`` for n rows and m objectives, so it suits small
archives or few objectives. :class:`HypervolumeOptions` selects faster forms of the same measure.

An individual row contributes only the region it dominates alone. A two-dimensional
sweep tracks the lowest and second-lowest active objective values. The strip between them
belongs to the lowest row alone. Slicing extends the sweep to three dimensions. In higher
dimensions the loss from removing a row gives its contribution. If the two volumes nearly
cancel, direct slicing avoids the subtraction. Monte Carlo sampling estimates exclusive
fractions of the bounding box by counting samples that exactly one row dominates.

Examples
--------
>>> reference_directions(2, 2)
array([[0. , 1. ],
       [0.5, 0.5],
       [1. , 0. ]])
>>> front = [[1, 3], [2, 1]]
>>> normalize_by_intercepts(front)
array([[0., 1.],
       [1., 0.]])
>>> hypervolume_contributions(front, [4, 4])
array([1., 4.])
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, as_float_array
from designoptpy.core.validation import validate_integer
from designoptpy.point.options import _validate_rng
from designoptpy.point.problem import _as_real_scalar


def reference_directions(
    n_objectives: int, partitions: int, *, inner_partitions: int | None = None
) -> FloatArray:
    """Return one or two Das-Dennis lattices on the unit simplex.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    n_objectives : int
        Number of coordinates, at least 2.
    partitions : int
        Positive number of divisions per outer edge.
    inner_partitions : int or None, default=None
        Positive number of divisions for a second lattice halfway toward the center.
        None gives only the outer lattice.

    Returns
    -------
    FloatArray
        Distinct rows with nonnegative coordinates that sum to one. Each layer has
        ``comb(p + n_objectives - 1, n_objectives - 1)`` rows before removing duplicates,
        where p is its partition count. Each layer has lexicographic order, outer first.

    Raises
    ------
    TypeError
        A count is not an integer.
    ValueError
        A count is below its minimum.
    """
    m = validate_integer(n_objectives, "n_objectives", minimum=2)
    partitions = validate_integer(partitions, "partitions", minimum=1)
    if inner_partitions is not None:
        inner_partitions = validate_integer(inner_partitions, "inner_partitions", minimum=1)

    def lattice(p: int) -> FloatArray:
        """Count the parts between each pair of successive separators."""
        slots = p + m - 1
        counts = np.empty((comb(slots, m - 1), m))
        for row, separators in enumerate(combinations(range(slots), m - 1)):
            counts[row] = np.diff((-1, *separators, slots)) - 1
        return counts

    outer = lattice(partitions) / partitions
    if inner_partitions is None:
        return outer
    # A single division rounds coincident inner and outer coordinates the same way.
    inner = (m * lattice(inner_partitions) + inner_partitions) / (2 * m * inner_partitions)
    layers = np.vstack((outer, inner))
    _, first = np.unique(layers, axis=0, return_index=True)
    return layers[np.sort(first)]


def _objective_matrix(objectives: ArrayLike, *, allow_empty: bool = False) -> FloatArray:
    """Check a finite matrix of minimized objectives."""
    values = as_float_array(objectives, name="objectives", ndim=2)
    if values.shape[1] == 0 or (not allow_empty and values.shape[0] == 0):
        raise ValueError("objectives must have at least one column and the required rows.")
    if not np.all(np.isfinite(values)):
        raise ValueError("objectives must be finite.")
    return values


def ideal_point(objectives: ArrayLike) -> FloatArray:
    """Return the sample minimum of each objective.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    objectives : array_like of shape (n_rows, n_objectives)
        Finite minimized objectives. Both dimensions must be positive.

    Returns
    -------
    FloatArray
        Ideal point of shape (n_objectives,). Different rows can supply the minima.

    Raises
    ------
    ValueError
        The input is empty or is not a finite matrix.
    """
    return np.min(_objective_matrix(objectives), axis=0)


def nadir_estimate(objectives: ArrayLike) -> FloatArray:
    """Estimate the nadir point from the worst values on the sample Pareto front.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    objectives : array_like of shape (n_rows, n_objectives)
        Finite minimized objectives. Both dimensions must be positive.

    Returns
    -------
    FloatArray
        Column maxima over nondominated rows, shape (n_objectives,).

    Raises
    ------
    ValueError
        The input is empty or is not a finite matrix.
    """
    values = _objective_matrix(objectives)
    return np.max(values[nondominated_mask(values)], axis=0)


def achievement_scalarizing_function(
    objectives: ArrayLike,
    reference: ArrayLike,
    weights: ArrayLike,
    *,
    augmentation: float = 0.0,
) -> FloatArray:
    """Score each minimized objective row against a reference point.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    objectives : array_like of shape (n_rows, n_objectives)
        Finite minimized values with at least one column.
    reference : array_like of shape (n_objectives,)
        Finite aspiration levels in the objective units.
    weights : array_like of shape (n_objectives,)
        Positive finite divisors. Smaller values give greater emphasis.
    augmentation : float, default=0
        Finite nonnegative multiplier of the sum of scaled deviations.

    Returns
    -------
    FloatArray
        Scores of shape (n_rows,). For ``d = (row - reference) / weights``, each score is
        ``max(d) + augmentation * sum(d)``. Lower scores are better.

    Raises
    ------
    ValueError
        An argument has the wrong shape or domain, or a calculation exceeds float64 range.
    """
    values = _objective_matrix(objectives, allow_empty=True)
    target = as_float_array(reference, name="reference")
    divisors = as_float_array(weights, name="weights")
    if target.shape != (values.shape[1],) or not np.all(np.isfinite(target)):
        raise ValueError("reference must hold one finite value per objective.")
    if divisors.shape != target.shape or not np.all(np.isfinite(divisors) & (divisors > 0)):
        raise ValueError("weights must hold one positive finite value per objective.")
    augmentation = _as_real_scalar(augmentation, name="augmentation")
    if not np.isfinite(augmentation) or augmentation < 0:
        raise ValueError("augmentation must be finite and nonnegative.")
    with np.errstate(over="ignore", invalid="ignore"):
        deviations = (values - target) / divisors
        scores = np.max(deviations, axis=1)
        if augmentation:
            scores += augmentation * np.sum(deviations, axis=1)
    if not np.all(np.isfinite(deviations)) or not np.all(np.isfinite(scores)):
        raise ValueError("The scaled deviations or scores exceed float64 range.")
    return scores


def normalize_by_intercepts(objectives: ArrayLike) -> FloatArray:
    """Translate objectives by the sample ideal point and scale by Deb-Jain intercepts.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    objectives : array_like of shape (n_rows, n_objectives)
        Finite minimized values with at least one column. The achievement function gives
        the selected axis a divisor of 1 and all other axes a divisor of 1e-6.

    Returns
    -------
    FloatArray
        Normalized rows with the input shape. Constant columns become zero. Values can
        exceed one. A singular fit or an intercept outside the positive observed range
        selects the nadir estimate. A zero front range then uses the full column range.

    Raises
    ------
    ValueError
        The input is not a finite matrix with objective columns, or arithmetic overflows.
    """
    values = _objective_matrix(objectives, allow_empty=True)
    if values.shape[0] == 0:
        return values.copy()
    with np.errstate(over="ignore"):
        shifted = values - ideal_point(values)
    if not np.all(np.isfinite(shifted)):
        raise ValueError("The objectives span more than the float64 range.")
    front = shifted[nondominated_mask(values)]
    m = values.shape[1]
    spans = np.max(shifted, axis=0)
    extremes = np.empty((m, m))
    for axis in range(m):
        # A common factor leaves the minimum unchanged and prevents overflow.
        weights = np.ones(m)
        weights[axis] = 1e6
        scores = achievement_scalarizing_function(front, np.zeros(m), weights)
        extremes[axis] = front[np.argmin(scores)]

    # Express the fit in units of column spans so the rank test is insensitive to units.
    scales = np.max(front, axis=0)
    if np.all(spans > 0):
        try:
            coefficients, _, rank, _ = np.linalg.lstsq(extremes / spans, np.ones(m), rcond=None)
            full_rank = rank == m
        except np.linalg.LinAlgError:
            full_rank = False
        # An intercept above the observed span has a scaled coefficient below one.
        if (
            full_rank
            and np.all(np.isfinite(coefficients))
            and np.all(coefficients >= 1 - m * np.finfo(float).eps)
        ):
            intercepts = spans / np.maximum(coefficients, 1)
            if np.all(intercepts > 0):
                scales = intercepts
    scales = np.where(scales > 0, scales, spans)
    with np.errstate(over="ignore"):
        normalized = np.divide(shifted, scales, out=np.zeros_like(shifted), where=scales > 0)
    if not np.all(np.isfinite(normalized)):
        raise ValueError("The normalized objectives exceed float64 range.")
    return normalized


@dataclass(frozen=True, slots=True)
class HypervolumeOptions:
    """Faster forms of the exact hypervolume computation of :func:`pareto_hypervolume`.

    Both options are off by default, and the default slicing computation stays bit-identical. Each
    option computes the same measure in exact arithmetic. Its floating-point value can differ in the
    last bits, because the terms of the sum and their order change. A value within rounding of a
    hypervolume target can therefore reach the target with one form and miss it with the other. The
    forms can also differ in availability (None), as each attribute states.

    Attributes
    ----------
    remove_contained_rows : bool, default=False
        True removes from every cross-section, at every depth of the slicing, the
        boxes that another box of the same cross-section contains. It reuses the previous
        cross-section measure when the remaining boxes did not change. A contained box adds no
        measure, and the cross-sections of successive slices are nested, so it adds nothing to a
        later slice either. Rows that are mutually nondominated in all objectives can still be
        contained in a cross-section, because the recursion drops the last coordinate. Availability:
        a contained box no longer contributes a thin slice, so an input whose only slice below the
        normal float64 range comes from a contained box gives a value, not None.
    incremental_three_objective_sweep : bool, default=False
        True replaces the slicing of three objectives (also the last three
        coordinates of the recursion for more objectives) by a dimension sweep: the boxes enter in
        the order of their last extent, and the cross-section area grows by the newly covered area
        of each box, instead of a new two-dimensional sweep per slice. The work is ``O(n log n)``
        comparisons; the staircase insertions into a Python list move up to ``n`` references each,
        so the worst case is ``O(n**2)`` fast memory moves. Availability: the value is None when an
        area term has positive factors and a product below the normal float64 range, or when a slice
        product is below that range.

    Raises
    ------
    TypeError
        An option is not a boolean.
    """

    remove_contained_rows: bool = False
    incremental_three_objective_sweep: bool = False

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        for name in ("remove_contained_rows", "incremental_three_objective_sweep"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")


def nondominated_mask(objectives: ArrayLike, *, tolerance: float = 0.0) -> np.ndarray:
    """Return the mask of the nondominated rows of a minimization objective matrix.

    The module docstring defines dominance. Equal rows do not dominate each other, so both stay
    nondominated.

    Parameters
    ----------
    objectives : array_like
        Finite objective values, one row per sample and one column per objective.
    tolerance : float
        Margin of a strict improvement, finite and at least 0, default 0.

    Returns
    -------
    np.ndarray
        Boolean mask, shape (n_samples,), True for each nondominated row.

    Raises
    ------
    ValueError
        ``objectives`` is not a nonempty finite matrix, or ``tolerance`` is negative or not finite.
    """

    values = as_float_array(objectives, name="objectives")
    tolerance = _as_real_scalar(tolerance, name="tolerance")
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("objectives must be a nonempty sample-major matrix.")
    if not np.all(np.isfinite(values)):
        raise ValueError("objectives must contain only finite values.")
    if tolerance < 0.0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and nonnegative.")
    # A row never dominates itself, so every row can compete with every row, itself included.
    mask: np.ndarray = _dominator_counts(values, values, tolerance) == 0
    return mask


_DOMINANCE_BLOCK_PAIRS = 2**20
"""Largest number of competitor-candidate pairs that one dominance block compares at once."""


def _dominator_counts(
    competitors: FloatArray, candidates: FloatArray, tolerance: float
) -> np.ndarray:
    """Count, for each candidate row, the competitor rows that dominate it.

    The relation is built one objective column at a time: a weak matrix accumulates
    ``competitor <= candidate`` with a logical and, and a strict matrix accumulates
    ``competitor < candidate - tolerance`` with a logical or. A pair is a dominance when both hold.
    A row never dominates itself, because ``value < value - tolerance`` is false. Blocks of
    competitor rows keep each pairwise matrix at about ``_DOMINANCE_BLOCK_PAIRS`` entries.

    Parameters
    ----------
    competitors : FloatArray
        Rows that can dominate, shape (n_competitors, n_objectives).
    candidates : FloatArray
        Rows that can be dominated, shape (n_candidates, n_objectives).
    tolerance : float
        Margin of a strict improvement, at least 0.

    Returns
    -------
    np.ndarray
        Integer count of dominating competitors per candidate, shape (n_candidates,).
    """
    counts = np.zeros(candidates.shape[0], dtype=np.int64)
    if competitors.shape[0] == 0 or candidates.shape[0] == 0:
        return counts
    shifted = candidates - tolerance
    block_size = max(1, _DOMINANCE_BLOCK_PAIRS // candidates.shape[0])
    for start in range(0, competitors.shape[0], block_size):
        block = competitors[start : start + block_size]
        weakly_better = np.ones((block.shape[0], candidates.shape[0]), dtype=bool)
        strictly_better = np.zeros_like(weakly_better)
        for column in range(candidates.shape[1]):
            # Exact weak dominance keeps the relation acyclic. The tolerance only decides
            # whether a strict improvement is large enough.
            weakly_better &= block[:, column, None] <= candidates[None, :, column]
            strictly_better |= block[:, column, None] < shifted[None, :, column]
        counts += np.count_nonzero(weakly_better & strictly_better, axis=0)
    return counts


_SMALLEST_NORMAL = float(np.finfo(np.float64).tiny)
"""Smallest positive normal float64; a smaller positive value has lost significand bits."""


def pareto_hypervolume(
    objectives: ArrayLike,
    reference_point: ArrayLike,
    *,
    options: HypervolumeOptions | None = None,
) -> float | None:
    """Return the hypervolume that minimized objective rows dominate up to a reference point.

    The hypervolume is the measure of the points ``z`` with ``row <= z <= reference_point`` for at
    least one row. A row that is not strictly below the reference point in every objective adds
    nothing, and an input without such a row gives 0. The module docstring describes the exact
    computation; :class:`HypervolumeOptions` selects faster forms of it.

    Parameters
    ----------
    objectives : array_like of shape (n_rows, n_objectives)
        Finite minimized objective rows. Integer data must have magnitudes of at most ``2**53``, so
        that its float64 conversion is exact.
    reference_point : array_like of shape (n_objectives,)
        Finite reference point in the units of the objectives, with the same integer rule.
    options : HypervolumeOptions | None
        Form of the computation. None uses the slicing computation.

    Returns
    -------
    float | None
        Hypervolume in the product of the objective units. None means unavailable: a distance to the
        reference point or the measure exceeds the float64 range, or a scaled distance, a partial
        product, or the measure falls below the normal float64 range, where measure can be lost.

    Raises
    ------
    ValueError
        The objectives are not a finite matrix with at least one column, the reference point is not
        a finite vector with one value per objective, or integer data exceeds ``2**53`` in
        magnitude.

    Notes
    -----
    The distances to the reference point of each objective are scaled by a power of two, so that
    their largest value lies in [0.5, 1). A power-of-two scaling is exact, so it changes no
    rounding, and the scale factor returns exactly at the end. It keeps a thin box from underflowing
    in an intermediate product: one row at the distances ``2**-600``, ``2**-600``, and ``2**500``
    has the hypervolume ``2**-700``, but the unscaled cross-section ``2**-1200`` is below the
    smallest float64 value. The same scaling prevents an intermediate overflow. It cannot help a row
    whose distance is more than about ``2**1021`` times smaller than the largest distance of its
    objective, or a slice whose product falls below the normal float64 range. Such a contribution
    would be lost or rounded without a bound, so the function returns None instead of a value that
    is too small. Tradeoff: a front with one such extreme row gives None, even when that row adds a
    negligible share.

    Examples
    --------
    >>> pareto_hypervolume([[1.0, 3.0], [2.0, 1.0]], [4.0, 4.0])
    7.0
    """

    values = _exact_float_values(objectives, "objectives")
    reference = _exact_float_values(reference_point, "reference_point")
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("objectives must be a matrix with at least one objective column.")
    if reference.shape != (values.shape[1],):
        raise ValueError("reference_point must hold one value per objective column.")
    if not (np.all(np.isfinite(values)) and np.all(np.isfinite(reference))):
        raise ValueError("objectives and reference_point must be finite.")
    covering = np.all(values < reference, axis=1)
    if not np.any(covering):
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        distances = reference[None, :] - values[covering]
    if not np.all(np.isfinite(distances)):
        return None
    # Scale each objective by a power of two, so the scaled products cannot overflow.
    _, exponents = np.frexp(np.max(distances, axis=0))
    with np.errstate(under="ignore"):
        scaled = np.ldexp(distances, -exponents[None, :])
    if np.any(scaled < _SMALLEST_NORMAL):
        return None
    scaled_measure = _dominated_measure(scaled, options or HypervolumeOptions())
    if scaled_measure is None:
        return None
    with np.errstate(over="ignore", under="ignore"):
        measure = float(np.ldexp(scaled_measure, int(np.sum(exponents))))
    if not np.isfinite(measure) or measure < _SMALLEST_NORMAL:
        return None
    return measure


def hypervolume_contributions(
    front: ArrayLike,
    reference: ArrayLike,
    *,
    monte_carlo_samples: int | None = None,
    rng: Generator | int | None = None,
) -> FloatArray | None:
    """Return each row's exclusive contribution to the dominated hypervolume.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    front : array_like of shape (n_rows, n_objectives)
        Finite minimized values with at least one column. Dominated rows can reduce
        other contributions. Integer data must have magnitude at most ``2**53``.
    reference : array_like of shape (n_objectives,)
        Finite reference point with the same integer rule as ``front``.
    monte_carlo_samples : int or None, default=None
        None uses exact geometry. A positive count requests uniform random samples.
        Tradeoff: sampling can reduce work in many dimensions but can miss a small
        contribution entirely or change the order of the rows by contribution.
    rng : numpy.random.Generator, int or None, default=None
        Generator or nonnegative seed for sampling. None uses fresh entropy when sampling.

    Returns
    -------
    FloatArray or None
        Contributions in input order, shape (n_rows,). Duplicates, dominated rows and rows
        outside the open reference box contribute zero. None means a required measure or
        intermediate calculation is outside the normal float64 range.

    Raises
    ------
    TypeError
        The sample count or random source has an invalid type.
    ValueError
        An argument has the wrong shape or domain, or a random source is given without
        a sample count.
    """
    values = _exact_float_values(front, "front")
    target = _exact_float_values(reference, "reference")
    if values.ndim != 2 or values.shape[1] == 0 or not np.all(np.isfinite(values)):
        raise ValueError("front must be a finite matrix with at least one objective column.")
    if target.shape != (values.shape[1],) or not np.all(np.isfinite(target)):
        raise ValueError("reference must hold one finite value per objective.")
    if monte_carlo_samples is not None:
        monte_carlo_samples = validate_integer(
            monte_carlo_samples, "monte_carlo_samples", minimum=1
        )
        _validate_rng(rng)
    elif rng is not None:
        raise ValueError("rng requires monte_carlo_samples.")
    contributions = np.zeros(len(values))
    covering = np.all(values < target, axis=1)
    if not np.any(covering):
        return contributions

    # Scale the coordinates before subtracting. A sweep needs differences between rows
    # even when those rows have indistinguishable distances to a distant reference point.
    rows = values[covering]
    largest = np.maximum(np.max(np.abs(rows), axis=0), np.abs(target))
    _, powers = np.frexp(largest)
    try:
        with np.errstate(over="raise", under="raise", invalid="raise"):
            rows = np.ldexp(rows, -powers)
            target = np.ldexp(target, -powers)
            shares: FloatArray | None
            if monte_carlo_samples is not None:
                shares = _sample_contributions(
                    rows, target, monte_carlo_samples, np.random.default_rng(rng)
                )
            elif rows.shape[1] <= 3:
                shares = _exclusive_sweep(rows, target)
            else:
                shares = _volume_losses(rows, target)
                if shares is None:
                    return None
            contributions[covering] = np.ldexp(shares, int(np.sum(powers)))
    except FloatingPointError:
        return None
    if np.any((contributions > 0) & (contributions < _SMALLEST_NORMAL)):
        return None
    return contributions


def _exclusive_sweep(rows: FloatArray, reference: FloatArray) -> FloatArray:
    """Accumulate each row's exclusive measure over slices of the last coordinate."""
    shares = np.zeros(len(rows))
    order = np.argsort(rows[:, -1], kind="stable")
    levels = np.append(rows[order, -1], reference[-1])
    widths = np.diff(levels)
    if rows.shape[1] == 1:
        shares[order[0]] = widths[0]
    elif rows.shape[1] == 2:
        lowest = second = reference[0]
        owner = order[0]
        for index, width in zip(order, widths, strict=True):
            x = rows[index, 0]
            if x < lowest:
                second, lowest, owner = lowest, x, index
            elif x < second:
                second = x
            shares[owner] += width * (second - lowest)
    else:
        for i in np.flatnonzero(widths > 0):
            active = order[: i + 1]
            section = _exclusive_sweep(rows[active, :-1], reference[:-1])
            shares[active] += widths[i] * section
    return shares


def _volume_losses(rows: FloatArray, reference: FloatArray) -> FloatArray | None:
    """Measure the loss after removing each unique nondominated row."""
    total = pareto_hypervolume(rows, reference)
    if total is None:
        return None
    losses = np.zeros(len(rows))
    for i, row in enumerate(rows):
        if np.count_nonzero(np.all(rows <= row, axis=1)) > 1:
            continue
        reduced = pareto_hypervolume(np.delete(rows, i, axis=0), reference)
        if reduced is None:
            return None
        losses[i] = total - reduced
        # If subtraction loses half or more of the significand, measure strips directly.
        if losses[i] <= np.sqrt(np.finfo(float).eps) * total:
            return _exclusive_sweep(rows, reference)
    return losses


def _sample_contributions(
    rows: FloatArray, reference: FloatArray, samples: int, generator: Generator
) -> FloatArray:
    """Count uniform samples with exactly one dominating row in bounded batches."""
    lower = np.min(rows, axis=0)
    spans = reference - lower
    thresholds = (rows - lower) / spans
    hits = np.zeros(len(rows), dtype=np.int64)
    batch_size = max(1, 2**18 // rows.shape[1])
    for start in range(0, samples, batch_size):
        count = min(batch_size, samples - start)
        points = generator.random((count, rows.shape[1]))
        owners = np.zeros(count, dtype=np.intp)
        coverage = np.zeros(count, dtype=np.intp)
        for i, threshold in enumerate(thresholds):
            covered = np.all(points >= threshold, axis=1)
            owners[covered] = i
            coverage += covered
        hits += np.bincount(owners[coverage == 1], minlength=len(rows))
    return (hits / samples) * np.prod(spans)


def _exact_float_values(value: ArrayLike | None, name: str) -> FloatArray:
    """Return a float64 copy of real data and reject integers that the conversion would round.

    A float64 value has a 53-bit significand, so it represents every integer of magnitude at most
    ``2**53`` exactly and rounds some larger integers.

    Raises
    ------
    ValueError
        The data is missing or complex, or integer data exceeds ``2**53`` in magnitude.
    """
    if value is None:
        raise ValueError(f"{name} is required.")
    array = np.asarray(value)
    if array.dtype.kind in "iu" and array.size:
        limit = 2**53
        if np.any(array > limit) or (array.dtype.kind == "i" and np.any(array < -limit)):
            raise ValueError(
                f"{name} holds integers beyond 2**53 in magnitude; their float64 conversion is "
                "inexact."
            )
    return np.array(as_float_array(array, name=name), dtype=np.float64)


def _dominated_measure(extents: FloatArray, options: HypervolumeOptions) -> float | None:
    """Return the measure of the union of the origin-anchored boxes ``[0, extents[i]]``.

    The boxes are sorted by their last extent in descending order. Between the levels ``L[i]`` and
    ``L[i+1]`` of the last coordinate, exactly the boxes ``0..i`` reach the slice. The slice measure
    is its thickness times the union measure of those boxes in the other coordinates. In two
    dimensions, that cross-section is the running maximum of the first extent.

    Parameters
    ----------
    extents : FloatArray
        Positive box extents, shape (n_boxes, n_dimensions), with at least one box and one
        dimension.
    options : HypervolumeOptions
        Form of the computation.

    Returns
    -------
    float | None
        Measure of the union. None when a positive slice product falls below the normal float64
        range, because its contribution can be lost.

    Notes
    -----
    With ``options.remove_contained_rows``, the slice loop keeps only the boxes of the cross-section
    that no other box of it contains. Each box enters the cross-section before the slice of its
    level is measured, also when it ties with the next level. A new box that a kept box contains
    changes nothing, and the slice reuses the previous cross-section measure. Otherwise the new box
    removes the kept boxes that it contains. With ``options.incremental_three_objective_sweep``,
    three dimensions use :func:`_three_dimension_sweep`.
    """
    if extents.shape[1] == 1:
        return float(np.max(extents[:, 0]))
    if extents.shape[1] == 3 and options.incremental_three_objective_sweep:
        return _three_dimension_sweep(extents)
    ordered = extents[np.argsort(-extents[:, -1], kind="stable")]
    levels = ordered[:, -1]
    thickness = levels - np.append(levels[1:], 0.0)
    if extents.shape[1] == 2:
        with np.errstate(under="ignore"):
            slices = thickness * np.maximum.accumulate(ordered[:, 0])
        if np.any((thickness > 0.0) & (slices < _SMALLEST_NORMAL)):
            return None
        return float(np.sum(slices))
    measure = 0.0
    if not options.remove_contained_rows:
        for index in np.flatnonzero(thickness > 0.0):
            section = _dominated_measure(ordered[: index + 1, :-1], options)
            if section is None:
                return None
            product = float(thickness[index]) * section
            if product < _SMALLEST_NORMAL:
                return None
            measure += product
        return measure
    # The cross-sections are nested: a box that another box contains adds nothing to this
    # slice or to a later one, so only the uncontained boxes enter the recursion.
    kept = np.empty((0, extents.shape[1] - 1), dtype=np.float64)
    kept_section: float | None = None
    changed = False
    for position in range(ordered.shape[0]):
        box = ordered[position, :-1]
        if not np.any(np.all(kept >= box, axis=1)):
            kept = np.vstack((kept[~np.all(kept <= box, axis=1)], box))
            changed = True
        if thickness[position] > 0.0:
            if changed:
                kept_section = _dominated_measure(kept, options)
                changed = False
            if kept_section is None:
                return None
            product = float(thickness[position]) * kept_section
            if product < _SMALLEST_NORMAL:
                return None
            measure += product
    return measure


def _three_dimension_sweep(extents: FloatArray) -> float | None:
    """Return the measure of a union of origin-anchored boxes in three dimensions by a sweep.

    The boxes enter in the descending order of their last extent. The cross-section below the level
    of a box is the union of the rectangles ``[0, x] x [0, y]`` of the boxes that entered so far.
    The function keeps it as a staircase: the rectangles that no other rectangle contains, sorted by
    ascending ``x``, which then have descending ``y``. A new rectangle ``(a, b)`` that a staircase
    rectangle contains adds no area. Otherwise it adds ``(x_j - x_previous) * (b - y_j)`` above each
    staircase rectangle that it contains, plus ``(a - x_last) * (b - y_next)`` up to its own ``a``.
    Here ``x_last`` is the right edge of the last contained rectangle (or of the rectangle before
    them), and ``y_next`` is the height of the next staircase rectangle (0 when none). The contained
    rectangles then leave the staircase. Each slice adds its thickness times the current area.
    Binary searches keep the work at ``O(n log n)`` comparisons.

    Parameters
    ----------
    extents : FloatArray
        Positive box extents, shape (n_boxes, 3), with at least one box.

    Returns
    -------
    float | None
        Measure of the union. None when an area term with two positive factors, or a slice product,
        falls below the normal float64 range, because measure can be lost.
    """
    ordered = extents[np.argsort(-extents[:, -1], kind="stable")]
    levels = ordered[:, -1]
    thickness = levels - np.append(levels[1:], 0.0)
    # The staircase: ascending x with descending y.
    xs: list[float] = []
    ys: list[float] = []
    area = 0.0
    measure = 0.0
    for index in range(ordered.shape[0]):
        a, b = float(ordered[index, 0]), float(ordered[index, 1])
        first_wider = bisect.bisect_left(xs, a)
        if not (first_wider < len(xs) and ys[first_wider] >= b):
            # The new rectangle contains the staircase rectangles with x <= a and y <= b. They
            # form the index range [first_contained, end), because y descends.
            end = bisect.bisect_right(xs, a)
            first_contained = end
            while first_contained > 0 and ys[first_contained - 1] <= b:
                first_contained -= 1
            left = xs[first_contained - 1] if first_contained > 0 else 0.0
            # Python float products underflow silently, so the test below sees every loss.
            for position in range(first_contained, end):
                width, height = xs[position] - left, b - ys[position]
                if width > 0.0 and height > 0.0 and width * height < _SMALLEST_NORMAL:
                    return None
                area += width * height
                left = xs[position]
            next_height = ys[end] if end < len(ys) else 0.0
            width, height = a - left, b - next_height
            if width > 0.0 and height > 0.0 and width * height < _SMALLEST_NORMAL:
                return None
            area += width * height
            xs[first_contained:end] = [a]
            ys[first_contained:end] = [b]
        if thickness[index] > 0.0:
            product = float(thickness[index]) * area
            if product < _SMALLEST_NORMAL:
                return None
            measure += product
    return measure
