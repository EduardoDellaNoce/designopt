# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Grow, sample, evaluate, and trim axis-aligned solution spaces.

Solution space optimization (SSO) keeps each candidate hyperrectangle inside the design domain.
Sampled requirement labels determine which unacceptable designs to exclude.
Arrays have shape ``(n_samples, n_variables)``, with one sample per row. All indices are zero based.
Lengths use the design-variable units. Products of lengths use the corresponding product of units.

Theory and limitations
----------------------
Box SSO alternates two moves. Growth moves every face of the candidate box outward by the growth
rate ``g`` times the design-space width of its variable, so the box reaches unexplored designs.
Trimming removes the sampled evidence of violation. One iteration does these steps:

1. In the exploration phase, grow the box and clip it to the design space.
2. Draw designs uniformly inside the box and evaluate their requirement deficits.
3. Label each row acceptable and useful under the selected requirement space.
4. Trim: move faces until the rejected rows are outside, and keep the viable rows (acceptable
   and useful) inside when possible. A new face lies between the nearest viable coordinate
   ``v`` and the removed coordinate ``r``, at ``v + s * (r - v)`` for the trimming slack ``s``.
5. In exploration, adapt the growth rate from the observed purity and volume growth.

The consolidation phase repeats steps 2 to 4 without growth, so trimming can make the sampled
box pure. Purity is the fraction of evaluated rows that are acceptable. Trimming keeps the
candidate box with the largest measure; the default measure is the box volume times the
fraction of useful rows (:func:`box_measure_volume`).

Alternating growth and trimming approximates the largest acceptable box near the seed. The
search uses finite samples only, so it cannot prove that every design inside the returned box
is acceptable. :func:`designoptpy.sso.estimate_solution_space_purity` checks a returned box with
independent samples.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from time import perf_counter
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import DesignEvaluation, DesignEvaluator
from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box, bounding_boxes, box_measure, box_volumes, grow_box

from ._iteration import _change_ratio, _common_metric_fields, _retained_fields
from ._sample_contracts import _points, _trim_inputs
from ._workflow_policy import (
    _classify_termination,
    _clip_growth_rate,
    _operation_summary,
    _update_growth_rate,
    _validate_trimming_work,
)
from ._workflow_policy import (
    growth_rate_adaptation_linear as growth_rate_adaptation_linear,
)
from ._workflow_policy import (
    growth_rate_adaptation_volume as growth_rate_adaptation_volume,
)
from ._workflow_policy import (
    growth_rate_adaptation_volume_conservative as growth_rate_adaptation_volume_conservative,
)
from .evaluation import evaluate, label_evaluation
from .models import (
    BoxIterationRecord,
    BoxOptimizationResult,
    BoxRunMetrics,
    BoxSsoOptions,
    DesignLabels,
    FinalizationTimings,
    GrowthRateUpdate,
    IterationTimings,
    LeannessPolicy,
    OptimizationPhase,
    SsoTerminationReason,
    TrimmingOrderMode,
    TrimmingPasses,
    coerce_box,
)

_LOGGER = logging.getLogger(__name__)

BoxMeasure = Callable[[Box, float | None], float]


@dataclass(frozen=True, slots=True, eq=False)
class BoxTrimResult(ImmutableArrayRecord):
    """Selected box/measure and diagnostics that report actual bounded-search work.

    Iteration yields the selected box and measure for geometric callers.
    Search completeness and residual requested exclusions are separate facts;
    neither establishes unsampled feasibility. Omitted configured function search
    facts are ``None`` rather than fabricated completed work. The record stores its array
    as a read-only copy and compares values exactly.

    Attributes
    ----------
    candidate_box : Box
        Selected box.
    measure : float
        Measured objective of ``candidate_box``.
    passes_completed : int or None, default=None
        Evaluated order and anchor passes, or ``None`` when the producer did not report them.
    search_complete : bool or None, default=None
        Whether every requested pass ran, or ``None`` when not reported.
    residual_exclusions : int or None, default=None
        Requested exclusions (rows listed in any removal order) that remain inside
        ``candidate_box``. Box membership includes the boundary.
    residual_exclusion_indices : IntArray or None, default=None
        Zero-based rows of the trimming input that ``residual_exclusions`` counts, in
        ascending order, as ``int64``. Its length equals ``residual_exclusions`` when both are
        available. ``None`` when the producer did not report the rows.
    """

    candidate_box: Box
    measure: float
    passes_completed: int | None = None
    search_complete: bool | None = None
    residual_exclusions: int | None = None
    residual_exclusion_indices: IntArray | None = None

    @property
    def all_requested_exclusions_removed(self) -> bool | None:
        """Return whether no requested exclusion remains inside the selected box.

        No call-time inputs.

        Returns
        -------
        bool or None
            ``residual_exclusions == 0``, or ``None`` when the count is unavailable. An empty
            removal order requests nothing, so it gives True. Inclusive boundaries, a slack of
            one, or rows that share coordinates with viable rows can leave an exclusion
            inside.
        """
        return None if self.residual_exclusions is None else self.residual_exclusions == 0

    def __iter__(self) -> Iterator[Box | float]:
        """Yield the selected geometric result and its measured objective.

        No call-time inputs.

        Yields
        ------
        Box or float
            First yield the selected candidate_box, then its measured objective.
            This two-item order supports unpacking the trimming result.
        """
        yield self.candidate_box
        yield self.measure


@dataclass(frozen=True, slots=True)
class BoxTrimmingControls:
    """Work cap that box SSO passes to a box trimmer.

    Box solution space optimization (SSO) calls every box trimmer with the keyword
    ``controls``. The built-in and custom trimmers receive the same object, so wrapping a
    trimmer does not change its cap. A custom trimmer must honor ``maximum_passes``. With a
    pass cap, it must also return a :class:`BoxTrimResult` that reports ``passes_completed``
    and ``search_complete``. :func:`trim_box` accepts the cap only through ``controls``.

    Attributes
    ----------
    maximum_passes : int or None, default=None
        Positive cap on evaluated order/anchor passes. A capped search returns its best
        completed candidate and reports ``search_complete=False``. ``None`` sets no cap.

    Raises
    ------
    ValueError
        If ``maximum_passes`` is not a positive integer or ``None``.
    """

    maximum_passes: int | None = None

    def __post_init__(self) -> None:
        """Require a positive integer pass cap or None.

        No call-time inputs.

        The method reads ``maximum_passes`` from the trimming controls. A supplied cap must be
        a positive non-Boolean integer. None leaves repeated passes uncapped. The check does
        not run trimming or assert that any pass improves the box.

        Returns
        -------
        None
            No return value.
        """
        if self.maximum_passes is not None and (
            isinstance(self.maximum_passes, bool)
            or not isinstance(self.maximum_passes, int)
            or self.maximum_passes < 1
        ):
            raise ValueError("maximum_passes must be a positive integer or None")


# Shared default of the built-in trimmer. The record is frozen, so sharing it is safe.
_DEFAULT_BOX_TRIMMING_CONTROLS = BoxTrimmingControls()


def _available_measure(measure: BoxMeasure, box: Box) -> float | None:
    """Return the unweighted measure of a box, or None when it is not finite.

    A completed run keeps its result when a summary measure overflows. The metric is then
    unavailable. A result of another type or a negative value still raises an error, because
    it breaks the measure contract.

    Parameters
    ----------
    measure : BoxMeasure
        Measure function called as ``measure(box, 1.0)``.
    box : Box
        Box to measure.

    Returns
    -------
    float or None
        Finite nonnegative measure, or ``None`` for an infinite or NaN value.

    Raises
    ------
    ValueError
        If the result is not a real scalar or is negative.
    """
    raw = np.asarray(measure(box, 1.0))
    if raw.ndim != 0 or raw.dtype.kind not in "buif" or raw < 0:
        raise ValueError("measure must return a finite nonnegative real scalar")
    return float(raw) if np.isfinite(raw) else None


def _measure_value(measure: BoxMeasure, box: Box, fraction: float | None) -> float:
    """Validate every measure function result at the public boundary.

    Parameters
    ----------
    measure : BoxMeasure
        Measure function called as ``measure(box, fraction)``.
    box : Box
        Box to measure.
    fraction : float or None
        Useful fraction in ``[0, 1]`` passed to ``measure``. ``None`` means that no sampled row
        gives a fraction.

    Returns
    -------
    float
        Finite nonnegative measure.

    Raises
    ------
    ValueError
        If the result is not a finite nonnegative real scalar.
    """
    raw = np.asarray(measure(box, fraction))
    if raw.ndim != 0 or raw.dtype.kind not in "buif" or not np.isfinite(raw) or raw < 0:
        raise ValueError("measure must return a finite nonnegative real scalar")
    return float(raw)


def _normalized_geometric_volume(box: Box, domain: Box) -> float:
    """Return the volume of a box relative to the design-space volume.

    The value is ``prod(box.lengths / domain.lengths)``, in ``[0, 1]`` for a box inside the
    domain. A domain with a zero-width variable gives every box inside it zero width in that
    variable, so the function returns zero.

    Parameters
    ----------
    box : Box
        Box inside ``domain``.
    domain : Box
        Design space of equal dimension.

    Returns
    -------
    float
        Normalized geometric volume in ``[0, 1]``.

    Notes
    -----
    Growth adaptation needs a geometric volume, because purity times volume estimates the
    acceptable volume only for a volume. The configured ``BoxSsoOptions.measure`` can weight
    side lengths or describe another objective, so growth adaptation does not use it.
    :func:`designoptpy.core.geometry.box_measure` divides each side length by its domain width
    and accumulates binary exponents, so wide and thin intervals compensate without an
    intermediate overflow or underflow.
    """
    if np.any(domain.lengths == 0):
        return 0.0
    return box_measure(box, reference_box=domain)


def box_measure_volume(
    box: Box,
    fraction_useful: float | None = 1.0,
    *,
    weight: float | ArrayLike = 1.0,
    reference_box: Box | None = None,
) -> float:
    """Return the usefulness-weighted generalized volume of a box.

    A hyperrectangle is a box in any number of dimensions.
    The product of its interval lengths gives volume; the exponents change each variable's
    contribution.

    Parameters
    ----------
    box : Box
        Hyperrectangle to measure.
    fraction_useful : float or None, default=1.0
        Fraction of sampled points considered useful.  The geometric volume
        is multiplied by this value. ``None`` means that no sampled row gives a fraction, which
        differs from a zero fraction. The volume is then unweighted.
    weight : array-like, default=1.0
        Per-dimension exponents, broadcast to ``(box.dimension,)``.
    reference_box : Box or None, default=None
        Box of equal dimension with positive side lengths, such as the design space. Each
        side length is divided by the matching reference side length, which gives a
        dimensionless relative volume. ``None`` keeps physical units.

    Returns
    -------
    float
        ``fraction_useful * prod((box.lengths / reference_lengths) ** weight)``, nonnegative,
        from :func:`designoptpy.core.geometry.box_measure`. Intermediate products never overflow
        or underflow, so compensating side lengths give their finite product. A zero
        ``fraction_useful`` or a zero side length returns zero. A final volume above the
        float64 range returns ``+inf``; box SSO rejects it, because it checks every measure
        result and raises ``ValueError`` for a non-finite value. A final volume below the
        range returns zero.

    Raises
    ------
    ValueError
        If a weight is not finite and positive, ``fraction_useful`` lies outside ``[0, 1]``,
        or ``reference_box`` has another dimension or a zero side length.
    TypeError
        If ``reference_box`` is not a :class:`~designoptpy.core.geometry.Box` or None.

    Notes
    -----
    A weight other than one acts on the binary exponent of each side length. This changes a
    weighted volume at about 1e-15 relative to the plain power.
    """

    fraction = 1.0 if fraction_useful is None else fraction_useful
    if not np.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("fraction_useful must lie in [0, 1]")
    # box_measure validates the weights and the reference box. Box trimming calls this
    # measure once per candidate cut, so the weights are not validated twice.
    return box_measure(box, factor=float(fraction), weights=weight, reference_box=reference_box)


def box_measure_minimum_length(
    box: Box,
    fraction_useful: float | None = 1.0,
    *,
    weight: ArrayLike = 1.0,
) -> float:
    """Return the smallest weighted interval length of a box.

    ``fraction_useful`` belongs to the common measure-function interface, so every measure
    accepts it. This measure ignores it.

    Parameters
    ----------
    box : Box
        Hyperrectangle to measure.
    fraction_useful : float or None, default=1.0
        Ignored; part of the common measure-function interface.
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
    if np.any(~np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("weight must be positive and finite")
    return float(np.min(box.lengths / weights))


def sample_box(box: Box, number_samples: int, rng: np.random.Generator) -> FloatArray:
    """Draw independent uniformly distributed points from a box.

    Each sample uses the same lower and upper interval vectors. NumPy repeats these vectors across
    sample rows, called broadcasting.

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
    is_exclude: ArrayLike,
    score: ArrayLike,
    *,
    mode: TrimmingOrderMode = TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING,
    rng: np.random.Generator | int | None = None,
    order_preference: Callable[[FloatArray], object] | None = None,
) -> np.ndarray:
    """Order excluded samples for greedy trimming.

    Parameters
    ----------
    is_exclude : array-like of bool, shape (n_samples,)
        Mask selecting samples that may be removed.
    score : array-like of float, shape (n_samples,)
        Ranking score aligned with ``is_exclude``. Positive infinity represents
        explicit requirement rejection and sorts after finite scores ascending.
        Negative infinity sorts before finite scores ascending.
    mode : TrimmingOrderMode, default=TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING
        Ascending, descending, both, or random ordering policy. Ascending and
        descending orders use independent stable sorts. Equal scores preserve
        original sample order in both directions. ``SCORE_ASCENDING_THEN_DESCENDING`` returns
        these two orders.
    rng : numpy.random.Generator | int | None
        Generator used only for random ordering.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    order_preference : callable, optional
        Custom low-level ordering configured function receiving scores for excluded rows.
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
        If masks and scores are not aligned one-dimensional arrays, or a score
        contains NaN.

    Notes
    -----
    Infinite scores have a defined sort position, so they give a complete order. A NaN score has
    no position.
    """

    exclude = np.asarray(is_exclude, dtype=bool)
    scores = np.asarray(score, dtype=float)
    if exclude.ndim != 1 or scores.shape != exclude.shape or np.any(np.isnan(scores)):
        raise ValueError("is_exclude and score must be aligned; score cannot contain NaN")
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
    if mode is TrimmingOrderMode.SCORE_ASCENDING:
        return ranked[:, None]
    if mode is TrimmingOrderMode.SCORE_DESCENDING:
        return indices[np.argsort(-scores[indices], kind="stable")][:, None]
    if mode is TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING:
        descending = indices[np.argsort(-scores[indices], kind="stable")]
        return np.column_stack((ranked, descending))
    generator = np.random.default_rng(rng)
    return generator.permutation(indices)[:, None]


def _candidate_statistics(
    box: Box,
    inside: BoolArray,
    viable: BoolArray,
    measure: BoxMeasure,
) -> tuple[float, int]:
    """Return candidate measure and viable count for an inclusion mask.

    The useful fraction passed to the measure is the viable share of the inside rows. A box
    with no inside row gets the fraction zero.

    Parameters
    ----------
    box : Box
        Candidate box.
    inside : BoolArray, shape (n_samples,)
        True for a sample inside ``box``.
    viable : BoolArray, shape (n_samples,)
        True for an acceptable and useful sample.
    measure : BoxMeasure
        Measure function.

    Returns
    -------
    tuple[float, int]
        Finite nonnegative measure, and the number of viable samples inside the box.
    """
    viable_count = int(np.count_nonzero(inside & viable))
    inside_count = int(np.count_nonzero(inside))
    fraction = viable_count / inside_count if inside_count else 0.0
    return _measure_value(measure, box, fraction), viable_count


def _is_better_box_trim(
    measure_candidate: float,
    viable_candidate: int,
    excluded_candidate: int,
    measure_current: float,
    viable_current: int,
    excluded_current: int,
) -> bool:
    """Rank a box by measure, then fewer retained requested exclusions, then more viable rows.

    The search starts with a current measure of ``-inf``. The public measure contract accepts
    only finite values, so the first allowed candidate always replaces that start.
    Volume cannot distinguish cuts when a domain coordinate is fixed. Sample counts then retain
    useful evidence and distinguish a completed exclusion from an unchanged boundary.
    An exact tie keeps the current box, which the search found first. This first-tie rule needs
    no geometric comparison; the search order is deterministic, so the choice is repeatable.

    Parameters
    ----------
    measure_candidate, measure_current : float
        Measures of the candidate and current boxes; the current measure can be ``-inf``.
    viable_candidate, viable_current : int
        Viable samples inside each box.
    excluded_candidate, excluded_current : int
        Samples requested for exclusion that each box still contains.

    Returns
    -------
    bool
        True when the candidate replaces the current box.
    """
    if measure_candidate != measure_current:
        return measure_candidate > measure_current
    if excluded_candidate != excluded_current:
        return excluded_candidate < excluded_current
    return viable_candidate > viable_current


# Storage bound of the boundary-move cache of one trim_box call (see the Notes of trim_box).
_BOUNDARY_MOVE_CACHE_BYTES = 32 * 2**20
# Python object headers of one stored state; about 1.2 to 1.4 KiB were measured.
_BOUNDARY_MOVE_STATE_HEADER_BYTES = 1536


@dataclass(frozen=True, slots=True)
class _BoundaryMoves:
    """Hold the anchor-independent data of the boundary moves of one trimming state.

    A trimming state is the current box, its inside samples, and the removal sample. Move
    ``2k`` moves the lower face of dimension ``k``, and move ``2k + 1`` its upper face. An
    anchor only restricts which moves are allowed, so this data does not depend on it.

    Attributes
    ----------
    new_lower, new_upper : FloatArray, shape (n_variables,)
        Face position of the lower and of the upper move in each dimension.
    fits : BoolArray, shape (2 * n_variables,)
        Moves that do not cross the opposite face.
    fractions : FloatArray, shape (2 * n_variables,)
        Viable share of the inside samples of each moved box, zero without inside samples.
    viable_counts, excluded_counts : IntArray, shape (2 * n_variables,)
        Viable samples and samples requested for exclusion inside each moved box.
    volumes : FloatArray or None
        Built-in volume measure of each fitting move, NaN for the other moves. ``None`` for
        another measure, which :func:`_best_boundary_move` calls for each allowed move.
    """

    new_lower: FloatArray
    new_upper: FloatArray
    fits: BoolArray
    fractions: FloatArray
    viable_counts: IntArray
    excluded_counts: IntArray
    volumes: FloatArray | None


def _boundary_moves(
    points: FloatArray,
    viable: BoolArray,
    count_weights: IntArray,
    inside: BoolArray,
    current: Box,
    remove_index: int,
    slack: float,
    measure: BoxMeasure,
) -> _BoundaryMoves:
    """Return the boundary moves that exclude one removal sample, with their counts.

    In each dimension, the lower face can move up and the upper face down to the removal
    sample. Take ``slack`` below one and a viable inside sample on the retained side. The
    new face then lies between the removal sample and the nearest such sample:
    ``remove * slack + nearest * (1 - slack)``. This weighted average is linear interpolation.

    Parameters
    ----------
    points : FloatArray, shape (n_samples, n_variables)
        Samples, one per row.
    viable : BoolArray, shape (n_samples,)
        Viable samples.
    count_weights : IntArray, shape (3, n_samples)
        Integer rows: all ones, the viable samples, and the samples requested for exclusion.
        One matrix product with the move masks counts all three per move.
    inside : BoolArray, shape (n_samples,)
        Samples inside ``current``.
    current : Box
        Current box.
    remove_index : int
        Zero-based index of the sample to exclude; it lies inside ``current``.
    slack : float
        Interpolation fraction in ``[0, 1]``.
    measure : BoxMeasure
        Measure function. Only the built-in :func:`box_measure_volume` is evaluated here.

    Returns
    -------
    _BoundaryMoves
        Face positions, fitting moves, viable fractions, counts, and built-in volumes.

    Notes
    -----
    Each move changes one bound, so its membership is one inclusive comparison per sample.
    All moves of one removal sample are built as arrays. The built-in
    :func:`box_measure_volume` measures every fitting move in one
    :func:`~designoptpy.core.geometry.box_volumes` call, which repeats the arithmetic of
    :func:`~designoptpy.core.geometry.box_measure` exactly for each box.
    """
    dimension_count = points.shape[1]
    remove = points[remove_index]
    kept = points[inside & viable]
    # Nearest viable inside coordinate on each retained side of the removal sample. The
    # infinite fill marks a side without such a coordinate, because every sample is finite.
    closest_lower = np.min(kept, axis=0, where=kept >= remove, initial=np.inf)
    closest_upper = np.max(kept, axis=0, where=kept <= remove, initial=-np.inf)
    for dimension in np.flatnonzero((closest_lower == 0.0) | (closest_upper == 0.0)):
        # The coordinates -0.0 and +0.0 tie, and the reduction order decides which sign is
        # kept. Repeat the one-dimensional reduction of the move-by-move search there.
        coordinate = kept[:, dimension]
        greater = coordinate[coordinate >= remove[dimension]]
        lesser = coordinate[coordinate <= remove[dimension]]
        closest_lower[dimension] = np.min(greater) if greater.size else np.inf
        closest_upper[dimension] = np.max(lesser) if lesser.size else -np.inf
    new_lower, new_upper = remove.copy(), remove.copy()
    if slack < 1:
        has_lower, has_upper = closest_lower < np.inf, closest_upper > -np.inf
        # The move-by-move search formed the nearest-coordinate term in Python floats, which
        # never signal an underflow, so no NumPy error setting applies to it here either.
        with np.errstate(under="ignore"):
            lower_term = closest_lower[has_lower] * (1 - slack)
            upper_term = closest_upper[has_upper] * (1 - slack)
        new_lower[has_lower] = remove[has_lower] * slack + lower_term
        new_upper[has_upper] = remove[has_upper] * slack + upper_term
    fits = np.empty(2 * dimension_count, dtype=bool)
    fits[0::2] = new_lower <= current.upper
    fits[1::2] = current.lower <= new_upper
    masks = np.empty((points.shape[0], 2 * dimension_count), dtype=bool)
    masks[:, 0::2] = points >= new_lower
    masks[:, 1::2] = points <= new_upper
    masks &= inside[:, None]
    # One exact integer product counts the inside, viable, and requested samples of each move.
    inside_counts, viable_counts, excluded_counts = count_weights @ masks
    fractions = np.where(inside_counts > 0, viable_counts / np.maximum(inside_counts, 1), 0.0)
    volumes = None
    if measure is box_measure_volume:
        lowers = np.repeat(current.lower[None, :], 2 * dimension_count, axis=0)
        uppers = np.repeat(current.upper[None, :], 2 * dimension_count, axis=0)
        diagonal = np.arange(dimension_count)
        lowers[2 * diagonal, diagonal] = new_lower
        uppers[2 * diagonal + 1, diagonal] = new_upper
        fitting = np.flatnonzero(fits)
        volumes = np.full(2 * dimension_count, np.nan)
        volumes[fitting] = box_volumes(lowers[fitting], uppers[fitting], fractions[fitting])
    # The count rows are views of one product matrix. Copies let a cached state release the
    # unused row of inside counts, so the stored bytes match the cache estimate of trim_box.
    return _BoundaryMoves(
        new_lower,
        new_upper,
        fits,
        fractions,
        viable_counts.copy(),
        excluded_counts.copy(),
        volumes,
    )


def _moved_box(current: Box, moves: _BoundaryMoves, move: int) -> Box:
    """Return the current box with the face of one boundary move at its new position.

    Parameters
    ----------
    current : Box
        Current box.
    moves : _BoundaryMoves
        Boundary moves of the current trimming state.
    move : int
        Move index: ``2k`` moves the lower face of dimension ``k``, ``2k + 1`` its upper face.

    Returns
    -------
    Box
        Box with one bound replaced.
    """
    dimension, is_upper = divmod(move, 2)
    lower, upper = current.lower.copy(), current.upper.copy()
    if is_upper:
        upper[dimension] = moves.new_upper[dimension]
    else:
        lower[dimension] = moves.new_lower[dimension]
    return Box(lower, upper)


def _best_boundary_move(
    points: FloatArray,
    inside: BoolArray,
    current: Box,
    moves: _BoundaryMoves,
    anchor: int | None,
    measure: BoxMeasure,
) -> tuple[Box, BoolArray] | None:
    """Return the best boundary move that excludes one removal sample, or ``None``.

    A move must keep ``anchor`` inside and must not cross the opposite face. The allowed moves
    are ranked as :func:`_is_better_box_trim` ranks them, and the first best move in dimension
    order, lower face first, wins.

    Parameters
    ----------
    points : FloatArray, shape (n_samples, n_variables)
        Samples, one per row.
    inside : BoolArray, shape (n_samples,)
        Samples inside ``current``.
    current : Box
        Current box.
    moves : _BoundaryMoves
        Boundary moves of the removal sample, from :func:`_boundary_moves`.
    anchor : int or None
        Zero-based index of a protected sample, or ``None``.
    measure : BoxMeasure
        Measure function called as ``measure(box, viable_fraction)``.

    Returns
    -------
    tuple of Box and BoolArray, or None
        The moved box and the samples inside it, or ``None`` when no move is allowed.

    Raises
    ------
    ValueError
        If a measure is not a finite nonnegative real scalar.

    Notes
    -----
    ``moves`` holds the built-in volume of each move. Another measure is called once per
    allowed move, in ranking order.
    """
    allowed = moves.fits.copy()
    if anchor is not None:
        allowed[0::2] &= points[anchor] >= moves.new_lower
        allowed[1::2] &= points[anchor] <= moves.new_upper
    candidates = np.flatnonzero(allowed)
    if moves.volumes is not None:
        values = moves.volumes[candidates]
        if not np.all(np.isfinite(values)):
            raise ValueError("measure must return a finite nonnegative real scalar")
    else:
        values = np.array(
            [
                _measure_value(
                    measure, _moved_box(current, moves, int(move)), float(moves.fractions[move])
                )
                for move in candidates
            ],
            dtype=np.float64,
        )
    if candidates.size == 0:
        return None
    # The ranking of _is_better_box_trim is lexicographic: larger measure, then fewer requested
    # exclusions, then more viable samples. Narrow the moves in that order; the first remaining
    # move is the first best, as in a sequential scan.
    top = values == np.max(values)
    excluded = moves.excluded_counts[candidates]
    top &= excluded == np.min(excluded[top])
    retained = moves.viable_counts[candidates]
    top &= retained == np.max(retained[top])
    best = int(candidates[np.argmax(top)])
    dimension, is_upper = divmod(best, 2)
    if is_upper:
        kept = inside & (points[:, dimension] <= moves.new_upper[dimension])
    else:
        kept = inside & (points[:, dimension] >= moves.new_lower[dimension])
    return _moved_box(current, moves, best), kept


def trim_box(
    samples: ArrayLike,
    is_viable: ArrayLike,
    order: ArrayLike,
    candidate_box: Box | None = None,
    *,
    measure: BoxMeasure = box_measure_volume,
    slack: float = 0.5,
    passes: TrimmingPasses = TrimmingPasses.FULL,
    controls: BoxTrimmingControls = _DEFAULT_BOX_TRIMMING_CONTROLS,
) -> BoxTrimResult:
    """Trim a box by greedily removing nonviable samples.

    Each requested order is tried, optionally with viable samples as anchors.
    The candidate with greatest finite measured objective is selected; exact
    ties retain fewer requested exclusions, then preserve more viable samples.
    A remaining tie keeps the box that the search found first: the first cut in
    variable and lower-then-upper order, and the first pass in order and anchor order.
    A fixed coordinate makes volume zero, so sample counts distinguish these cuts.
    Greedy trimming chooses a cut for the current rejected sample, then processes the next sample.
    A viable anchor is a sample whose coordinates restrict cuts to protect that sample.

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
        The viable fraction counts acceptable and useful rows among rows inside the box.
        This cut ranking favored better trimmed boxes in practical studies. Ordinary
        optimizer measurement instead uses the useful fraction, as the problem defines it.
        Only the built-in :func:`box_measure_volume` itself ranks all moves of one trimming
        step with one array call. Every other function, also a ``functools.partial`` of
        :func:`box_measure_volume`, is called once per allowed move, up to
        ``2 * n_variables`` calls per step, each with a newly built box.
    slack : float, default=0.5
        Interpolation fraction from the nearest viable coordinate toward the
        removed coordinate; must lie in ``[0, 1]``. Every value, such as a NumPy scalar or a
        ``Fraction``, is converted with ``float(slack)``.
    passes : TrimmingPasses, default=TrimmingPasses.FULL
        SINGLE tries all orders without an anchor. FULL also tries each viable
        anchor initially inside the box. REDUCED marks as covered the anchors that the
        best pass of each anchor group retains. It accumulates the marks over the groups and
        continues with the first uncovered anchor (see :class:`TrimmingPasses`). The group's
        best pass uses the ranking that selects the result. Fewer passes save work
        but can select different geometry; FULL does not enumerate all possible cuts.
    controls : BoxTrimmingControls, default=BoxTrimmingControls()
        ``maximum_passes`` caps the evaluated order/anchor passes. The best completed
        candidate is returned with explicit search-completeness diagnostics.
        A skipped duplicate pass (see Notes) counts toward this cap.

    Returns
    -------
    BoxTrimResult
        Selected candidate/objective, completed-pass count, search completeness, and the
        requested exclusions that remain inside the selected box: their count and their
        zero-based rows of ``samples`` in ascending order (``residual_exclusion_indices``). A
        requested exclusion is a row listed in any column of ``order``. An empty order gives
        no rows. Unpacking yields the box and measure.

    Raises
    ------
    ValueError
        If array shapes, indices, or ``slack`` are invalid.

    Notes
    -----
    An anchored pass repeats the unanchored pass with the same removal order up to the
    position at which that unanchored pass excluded the anchor. Both passes start from the
    same box and samples. At each step, the anchor rule only removes candidate cuts that
    would exclude the anchor. Before that position, the unanchored pass selected cuts that
    kept the anchor, and removing other candidates cannot displace the first best candidate
    of a fixed ranking. The anchored pass therefore selects the same cuts there and reaches
    that position with the same box and inside samples.
    The function records, for each unanchored pass, the box before each order position and
    the position at which each sample left the box. An anchored pass starts at the position
    at which the unanchored pass excluded its anchor, from the recorded box and the samples
    that were still inside. It runs only the remaining removals, with the anchor rule.
    When the unanchored pass kept the anchor to the end, the anchored pass is an exact
    duplicate. Its box was already ranked, so ranking it again cannot change the selection,
    and the function does not run it. A shortened or skipped pass counts as completed in
    ``passes_completed`` and toward ``maximum_passes``. The best pass of its anchor group and
    the REDUCED coverage use its box and inside samples. The selected box and every reported
    count are the same as if every pass had run from the start. The skipped removals make no
    ``measure`` calls, so this reuse requires a measure that returns the same value for the
    same box and fraction.

    Different anchors often reach the same trimming state: the same box, inside samples, and
    removal sample. The face positions, the sample counts, and the built-in volumes of the
    boundary moves depend only on that state. The anchor only restricts which moves are
    allowed. The function therefore stores the moves of each state and reuses them when a pass
    reaches the state again, which is memoization. Another measure is still called for every
    allowed move. A stored state holds its packed inside mask (``n_samples / 8`` bytes), about
    ``98 * n_variables`` bytes of box and move arrays, and about 1.5 KiB of Python object
    headers. The cache keeps at most 32 MiB of such states, and it stores nothing when one
    state is larger than that. When it is full, it drops the state that a pass used least
    recently, which is least-recently-used (LRU) eviction. A dropped state is computed again
    when a pass reaches it, so the bound changes only the run time, not the result. One pass
    reaches a state again only when its order repeats a sample, so the cache stores nothing
    when at most one pass can run.
    """

    points, viable, removal = _trim_inputs(
        samples,
        is_viable,
        order,
        candidate_box.dimension if candidate_box is not None else None,
        "is_viable",
    )
    if not 0 <= slack <= 1:
        raise ValueError("slack must lie in [0, 1]")
    # A NumPy scalar or another number type would set the precision and error signals of the
    # interpolation; double precision keeps them independent of the type of the slack value.
    slack = float(slack)
    if removal.ndim == 1:
        removal = removal[:, None]
    initial = candidate_box or Box(np.min(points, axis=0), np.max(points, axis=0))
    if isinstance(passes, str):
        passes = parse_choice(passes, TrimmingPasses, name="passes")
    if not isinstance(controls, BoxTrimmingControls):
        raise TypeError("controls must be BoxTrimmingControls")
    maximum_passes = controls.maximum_passes
    initial_inside = initial.contains(points)
    if removal.size == 0:
        # An empty order requests no exclusion, so none can remain.
        initial_measure, _ = _candidate_statistics(initial, initial_inside, viable, measure)
        return BoxTrimResult(initial, initial_measure, 0, True, 0, np.empty(0, dtype=np.int64))

    best_box = initial
    best_measure = -np.inf
    best_viable_count = -1
    best_excluded_count = points.shape[0] + 1
    requested = np.zeros(points.shape[0], dtype=bool)
    requested[removal.ravel()] = True
    count_weights = np.vstack((np.ones(points.shape[0]), viable, requested)).astype(np.int64)
    pass_count = 0
    search_complete = True
    anchor_candidates = np.flatnonzero(viable & initial_inside)
    order_length = removal.shape[0]
    # Boundary moves of the states reached so far (box, inside samples, removal sample), in
    # the order of their last use. One pass reaches a state again only when its order repeats
    # a sample, so the cache needs two passes. Its states fill at most
    # _BOUNDARY_MOVE_CACHE_BYTES (see Notes).
    moves_by_state: dict[tuple[bytes, bytes, bytes, int], _BoundaryMoves] = {}
    pass_limit = removal.shape[1] * (
        1 + (anchor_candidates.size if passes is not TrimmingPasses.SINGLE else 0)
    )
    if maximum_passes is not None:
        pass_limit = min(pass_limit, maximum_passes)
    state_bytes = (
        -(-points.shape[0] // 8) + 98 * points.shape[1] + _BOUNDARY_MOVE_STATE_HEADER_BYTES
    )
    # A state larger than the budget gives capacity zero, so the cache then stores nothing.
    cache_capacity = 0 if pass_limit < 2 else _BOUNDARY_MOVE_CACHE_BYTES // state_bytes
    # Final box, inside mask, measure, viable count, and excluded count of each unanchored
    # pass, in order-column order.
    unanchored: list[tuple[Box, BoolArray, float, int, int]] = []
    # Replay record of each unanchored pass: the box before each order position, and the
    # position at which each sample left the box (order_length for a sample that stayed).
    # Only anchored passes read it, so it is kept only when one can follow: with a viable
    # anchor, without SINGLE, and when the cap leaves room after the unanchored passes.
    unanchored_boxes: list[list[Box]] = []
    unanchored_exits: list[IntArray] = []
    keep_replay = (
        passes is not TrimmingPasses.SINGLE
        and anchor_candidates.size > 0
        and (maximum_passes is None or maximum_passes > removal.shape[1])
    )
    # Anchors covered by the best pass of an earlier group, or already processed.
    covered = np.zeros(anchor_candidates.size, dtype=bool)
    anchor: int | None = None

    # One iteration of this loop is one anchor group: one pass per removal order.
    while True:
        group_inside: BoolArray | None = None
        group_measure = -np.inf
        group_viable_count = -1
        group_excluded_count = points.shape[0] + 1
        for column_index, order_column in enumerate(removal.T):
            if maximum_passes is not None and pass_count >= maximum_passes:
                search_complete = False
                break
            pass_count += 1
            start = 0
            if anchor is not None:
                start = int(unanchored_exits[column_index][anchor])
            if start == order_length:
                # Exact duplicate of the unanchored pass (see Notes): count it, do not repeat
                # it. Its known result still competes for the best pass of this group.
                _, inside, value, viable_count, excluded_count = unanchored[column_index]
                if _is_better_box_trim(
                    value,
                    viable_count,
                    excluded_count,
                    group_measure,
                    group_viable_count,
                    group_excluded_count,
                ):
                    group_inside = inside
                    group_measure = value
                    group_viable_count = viable_count
                    group_excluded_count = excluded_count
                continue
            record = anchor is None and keep_replay
            boxes: list[Box] = []
            exits = np.full(points.shape[0] if record else 0, order_length, dtype=np.int64)
            if anchor is None:
                current = initial
                inside = initial_inside.copy()
            else:
                # Resume where the unanchored pass excluded the anchor (see Notes).
                current = unanchored_boxes[column_index][start]
                inside = initial_inside & (unanchored_exits[column_index] >= start)
            for position in range(start, order_length):
                remove_index = order_column[position]
                if record:
                    boxes.append(current)
                if not inside[remove_index]:
                    continue
                # Anchored passes often reach the same state; reuse its moves (see Notes).
                state: tuple[bytes, bytes, bytes, int] | None = None
                moves: _BoundaryMoves | None = None
                if cache_capacity > 0:
                    state = (
                        np.packbits(inside).tobytes(),
                        current.lower.tobytes(),
                        current.upper.tobytes(),
                        int(remove_index),
                    )
                    # Take the state out, so that it goes back in last as the latest used.
                    moves = moves_by_state.pop(state, None)
                if moves is None:
                    moves = _boundary_moves(
                        points,
                        viable,
                        count_weights,
                        inside,
                        current,
                        int(remove_index),
                        slack,
                        measure,
                    )
                if state is not None:
                    if len(moves_by_state) >= cache_capacity:
                        # Drop the least recently used state, the first in insertion order.
                        del moves_by_state[next(iter(moves_by_state))]
                    moves_by_state[state] = moves
                move = _best_boundary_move(points, inside, current, moves, anchor, measure)
                if move is not None:
                    if record:
                        exits[inside & ~move[1]] = position
                    current, inside = move
            value, viable_count = _candidate_statistics(current, inside, viable, measure)
            excluded_count = int(np.count_nonzero(inside & requested))
            if anchor is None:
                unanchored.append((current, inside, value, viable_count, excluded_count))
                unanchored_boxes.append(boxes)
                unanchored_exits.append(exits)
            if _is_better_box_trim(
                value,
                viable_count,
                excluded_count,
                best_measure,
                best_viable_count,
                best_excluded_count,
            ):
                best_box, best_measure = current, value
                best_viable_count = viable_count
                best_excluded_count = excluded_count
            if _is_better_box_trim(
                value,
                viable_count,
                excluded_count,
                group_measure,
                group_viable_count,
                group_excluded_count,
            ):
                group_inside = inside
                group_measure = value
                group_viable_count = viable_count
                group_excluded_count = excluded_count
        if not search_complete or passes is TrimmingPasses.SINGLE or anchor_candidates.size == 0:
            break
        # REDUCED: the anchors that the group's best pass retains are covered. FULL marks
        # only the processed anchors, so it visits every anchor in sample order.
        if passes is TrimmingPasses.REDUCED and group_inside is not None:
            covered |= group_inside[anchor_candidates]
        if anchor is not None:
            # Mark the anchor processed, also when no pass could retain it.
            covered[anchor_candidates == anchor] = True
        uncovered = np.flatnonzero(~covered)
        if uncovered.size == 0:
            break
        anchor = int(anchor_candidates[uncovered[0]])
    residual_rows = np.flatnonzero(best_box.contains(points) & requested).astype(np.int64)
    return BoxTrimResult(
        best_box,
        float(best_measure),
        pass_count,
        search_complete,
        int(residual_rows.size),
        residual_rows,
    )


def make_box_lean(
    samples: ArrayLike,
    is_keep: ArrayLike,
    order: ArrayLike,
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

    Notes
    -----
    For each removal row inside the box, each variable, and each side, the function tries to
    move that boundary to ``slack * removal + (1 - slack) * closest``. Here ``closest`` is the
    nearest kept coordinate inside the box on the side that remains, or the removal coordinate
    when no kept row lies there. A move is accepted only when the box keeps exactly the same
    kept rows.

    With ``slack < 1``, a move is skipped when ``closest`` equals the nearest coordinate of
    any inside row on the remaining side. While the removal row is inside, that nearest
    coordinate is the removal coordinate. The move is then skipped when a kept row shares the
    removal coordinate or no kept row lies on the remaining side. The new bound would then
    equal the removal coordinate. Bounds are inclusive, so such a move cannot exclude the
    removal row. It could only shrink the interval, for example to zero width, which destroys
    volume and later growth and sampling domains. Continuous uniform samples almost never
    tie; fixed variables, grid samplers, and discrete designs do.

    The function tests whether a removal row is inside only before the first move of that
    row. After a move has excluded the row, the nearest inside row on the remaining side is
    another row. A later move of the same row is then skipped when that nearest row is kept,
    so that face can stay beyond the kept rows.
    """

    points, keep, removal = _trim_inputs(
        samples,
        is_keep,
        order,
        candidate_box.dimension if candidate_box is not None else None,
        "is_keep",
    )
    if not 0 <= slack <= 1:
        raise ValueError("slack must lie in [0, 1]")
    removal = removal.reshape(-1)
    lean = candidate_box if candidate_box is not None else bounding_boxes(points, keep)[1]
    inside = lean.contains(points)
    keep_reference = inside & keep
    # Every inside row is kept, so no row can justify a move of a face.
    if np.array_equal(keep_reference, inside):
        return lean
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
                remaining_inside = coordinate[inside & remaining]
                if slack < 1 and remaining_inside.size:
                    nearest = float(
                        np.min(remaining_inside) if boundary == 0 else np.max(remaining_inside)
                    )
                    if closest == nearest:
                        # The nearest remaining row is kept, or is the removal row itself:
                        # the move cannot exclude the removal row (see Notes).
                        continue
                new_bound = float(remove_value * slack + closest * (1 - slack))
                lower, upper = lean.lower.copy(), lean.upper.copy()
                if boundary == 0:
                    lower[dimension] = new_bound
                else:
                    upper[dimension] = new_bound
                if np.any(lower > upper):
                    continue
                trial: Box | None = None
                if lean.lower[dimension] <= new_bound <= lean.upper[dimension]:
                    # The face moves inward in one coordinate, so only that column can drop
                    # rows. Bounds are inclusive, as in Box.contains.
                    trial_inside = inside & (
                        coordinate >= new_bound if boundary == 0 else coordinate <= new_bound
                    )
                else:
                    # Rounding of the interpolation moved the face outward: test every row.
                    trial = Box(lower, upper)
                    trial_inside = trial.contains(points)
                if np.array_equal(trial_inside & keep, keep_reference):
                    lean = Box(lower, upper) if trial is None else trial
                    inside = trial_inside
    return lean


def _record(
    phase: OptimizationPhase,
    rate: float | None,
    samples: FloatArray,
    evaluation_data: DesignEvaluation,
    labels: DesignLabels,
    before: Box,
    after: Box,
    measure_before: float,
    measure_after: float,
    options: BoxSsoOptions,
    timings: IterationTimings,
    trimming_result: BoxTrimResult | None = None,
    growth_rate_update: GrowthRateUpdate | None = None,
    growth_rate_after_rollback: float | None = None,
    geometry_change: float | None = None,
) -> BoxIterationRecord:
    """Build a read-only iteration record honoring all retention flags.

    Purity is the acceptable share of the evaluated samples, and zero for an empty sample.

    Parameters
    ----------
    phase : OptimizationPhase
        Phase of the iteration.
    rate : float | None
        Growth rate used, or ``None`` when no growth step ran.
    samples : FloatArray, shape (n_samples, n_variables)
        Evaluated designs.
    evaluation_data : DesignEvaluation
        Deficits of ``samples``.
    labels : DesignLabels
        Labels of ``samples``.
    before, after : Box
        Candidate box before and after trimming.
    measure_before, measure_after : float
        Measures of ``before`` and ``after``.
    options : BoxSsoOptions
        Run options; their ``save_...`` flags select the retained arrays.
    timings : IterationTimings
        Elapsed seconds of the iteration steps.
    trimming_result : BoxTrimResult | None, optional
        Trimming diagnostics, or ``None`` when trimming did not run.
    growth_rate_update : GrowthRateUpdate | None, optional
        Outcome of the exploration growth-rate update, or ``None`` in consolidation.
    growth_rate_after_rollback : float | None, optional
        Reduced rate after an adaptive rollback, or ``None``.
    geometry_change : float | None, optional
        Convergence metric of the batch, or ``None`` when no comparison ran.

    Returns
    -------
    BoxIterationRecord
        Counts, measures, purity, timings, and the retained arrays.
    """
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
        **_retained_fields(samples, evaluation_data, labels, options),
        timings=timings,
        box_before_trim=(before if options.save_candidate_box_before_trim else None),
        box_after_trim=(after if options.save_candidate_box_after_trim else None),
        interval_size_before_trim=before.lengths,
        interval_size_after_trim=after.lengths,
        trimming_search_complete=(trimming_result.search_complete if trimming_result else None),
        trimming_passes_completed=(trimming_result.passes_completed if trimming_result else None),
        residual_exclusions=(trimming_result.residual_exclusions if trimming_result else None),
        residual_exclusion_indices=(
            trimming_result.residual_exclusion_indices if trimming_result else None
        ),
        growth_rate_update=growth_rate_update,
        growth_rate_after_rollback=growth_rate_after_rollback,
        geometry_change=geometry_change,
    )


class _BoxTrimTimes(NamedTuple):
    """Seconds of the trimming stages of one box iteration, ``None`` for a stage that did not run.

    Attributes
    ----------
    trimming_order : float or None
        Removal order of the trimming search.
    trim : float or None
        Check of the order, the trimming function, and the checks of its result.
    leanness : float or None
        Iteration leanness pass with its own order.
    measure : float or None
        Measurement of the lean box.
    """

    trimming_order: float | None = None
    trim: float | None = None
    leanness: float | None = None
    measure: float | None = None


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
    trimmer: Callable[..., tuple[Box, float] | BoxTrimResult],
    measure_before: float,
    lean_orderer: Callable[..., np.ndarray],
) -> tuple[BoxTrimResult, _BoxTrimTimes]:
    """Apply configured trimming and optional per-iteration leanness.

    A rollback keeps the current box without trimming. Otherwise the function orders the
    nonacceptable samples for removal, calls the trimmer on the grown box, and checks that
    the trimmed box lies inside it. A batch without a nonacceptable sample needs no trimming:
    the function makes no trimmer call, keeps the grown box and its measure, and reports zero
    passes. With ``LeannessPolicy.ALWAYS``, it then removes
    boundaries that no useful sample supports and measures the lean box with its useful
    fraction.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_variables)
        Evaluated designs.
    labels : DesignLabels
        Labels of ``samples``.
    before : Box
        Grown box that the trimmer cuts.
    current : Box
        Current box, returned unchanged on rollback.
    current_measure : float
        Measure of ``current``.
    rollback : bool
        True when the iteration keeps the previous geometry.
    options : BoxSsoOptions
        Trimming order, slack, passes, work cap, and leanness policy.
    rng : numpy.random.Generator
        Generator of a random trimming order.
    measure : BoxMeasure
        Measure function.
    orderer : callable
        Trimming-order function.
    trimmer : callable
        Trimming function that returns a ``BoxTrimResult`` or ``(box, measure)``.
    measure_before : float
        Measure of ``before``, kept when the batch has no row to exclude.
    lean_orderer : callable
        Removal-order function of the leanness pass.

    Returns
    -------
    BoxTrimResult
        Trimmed (and possibly lean) box, its measure, and the trimming diagnostics with the
        count and the zero-based batch rows of the requested exclusions still inside the
        trimmed box. Iteration leanness changes the box but not these rows.
    _BoxTrimTimes
        Seconds of the removal order, the trimming function with the order and result checks,
        the leanness pass, and the lean-box measurement. A stage that did not run is ``None``:
        every stage after a rollback, and the leanness stages without
        ``LeannessPolicy.ALWAYS``.

    Raises
    ------
    ValueError
        If the trimmer returns a box outside ``before``, a measure that is not a finite
        nonnegative real scalar, or more passes than the work cap.
    """

    if rollback:
        return BoxTrimResult(current, current_measure), _BoxTrimTimes()
    start = perf_counter()
    order = orderer(
        ~labels.is_acceptable,
        labels.score,
        mode=options.trimming_order,
        rng=rng,
    )
    order_time = perf_counter() - start
    start = perf_counter()
    _, _, order = _trim_inputs(
        samples, labels.is_acceptable_and_useful, order, before.dimension, "is_viable"
    )
    raw_result: tuple[Box, float] | BoxTrimResult
    if np.all(labels.is_acceptable):
        raw_result = BoxTrimResult(before, measure_before, 0, True, 0)
    else:
        raw_result = trimmer(
            samples,
            labels.is_acceptable_and_useful,
            order,
            before,
            measure=measure,
            slack=options.trimming_slack,
            passes=options.trimming_passes,
            controls=BoxTrimmingControls(options.maximum_trimming_passes),
        )
    _validate_trimming_work(raw_result, options.maximum_trimming_passes)
    if isinstance(raw_result, BoxTrimResult):
        after, measure_after = raw_result.candidate_box, raw_result.measure
    else:
        after, measure_after = raw_result
    raw_measure = np.asarray(measure_after)
    if raw_measure.ndim != 0 or raw_measure.dtype.kind not in "buif":
        raise ValueError("trimmer measure must be a finite nonnegative real scalar")
    diagnostics = (
        raw_result
        if isinstance(raw_result, BoxTrimResult)
        else BoxTrimResult(after, float(measure_after))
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
    # Recount the requested exclusions inside the trimmed box for every trimmer, so a custom
    # trimmer that returns (box, measure) also reports them.
    requested_rows = np.unique(order).astype(np.int64)
    residual_rows = requested_rows[after.contains(samples)[requested_rows]]
    diagnostics = replace(
        diagnostics,
        residual_exclusions=int(residual_rows.size),
        residual_exclusion_indices=residual_rows,
    )
    trim_time = perf_counter() - start
    if options.apply_leanness is not LeannessPolicy.ALWAYS:
        return diagnostics, _BoxTrimTimes(order_time, trim_time)
    after, lean_measure, lean_times = _apply_box_leanness(
        samples, labels, after, options, rng, measure, lean_orderer
    )
    # The residual exclusions describe the trimmed box, not the lean box.
    lean_result = BoxTrimResult(
        after,
        lean_measure,
        diagnostics.passes_completed,
        diagnostics.search_complete,
        diagnostics.residual_exclusions,
        diagnostics.residual_exclusion_indices,
    )
    return lean_result, lean_times._replace(trimming_order=order_time, trim=trim_time)


def _apply_box_leanness(
    samples: FloatArray,
    labels: DesignLabels,
    box: Box,
    options: BoxSsoOptions,
    rng: np.random.Generator,
    measure: BoxMeasure,
    orderer: Callable[..., np.ndarray],
) -> tuple[Box, float, _BoxTrimTimes]:
    """Apply per-iteration leanness to one box and measure the lean box.

    The function orders the rows that are not useful by ``options.leanness_order`` (from low
    to high score by default). It removes the boundaries that no acceptable and useful row
    supports (:func:`make_box_lean`). It then
    measures the lean box with the useful fraction of the rows still inside it. A lean box
    without a row has no fraction, so the measure receives ``None``: no rows give no
    information, and a zero would state an empty box. Both the
    trimming path and a consolidation batch that meets ``consolidation_purity`` call this
    function under ``LeannessPolicy.ALWAYS``, so purity skips trimming, not leanness.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_variables)
        Evaluated designs of the iteration.
    labels : DesignLabels
        Labels of ``samples``.
    box : Box
        Box to make lean: the trimmed box, or the current box of a pure batch.
    options : BoxSsoOptions
        Supplies the trimming slack and ``leanness_order``.
    rng : numpy.random.Generator
        Generator passed to the order function.
    measure : BoxMeasure
        Measure function.
    orderer : callable
        Removal-order function of leanness.

    Returns
    -------
    tuple[Box, float, _BoxTrimTimes]
        Lean box, which keeps every acceptable and useful row of ``box``, its finite
        nonnegative measure, and the seconds of the leanness pass (``leanness``) and of the
        lean-box measurement (``measure``).

    Raises
    ------
    ValueError
        If the measure function returns a value that is not a finite nonnegative real scalar.
    """
    start = perf_counter()
    lean_order = orderer(
        ~labels.is_useful,
        labels.score,
        mode=options.leanness_order,
        rng=rng,
    )
    lean = make_box_lean(
        samples,
        labels.is_acceptable_and_useful,
        lean_order,
        box,
        slack=options.trimming_slack,
    )
    leanness_time = perf_counter() - start
    start = perf_counter()
    inside = lean.contains(samples)
    inside_count = int(np.count_nonzero(inside))
    useful_fraction = (
        np.count_nonzero(inside & labels.is_useful) / inside_count if inside_count else None
    )
    lean_measure = _measure_value(measure, lean, useful_fraction)
    return lean, lean_measure, _BoxTrimTimes(leanness=leanness_time, measure=perf_counter() - start)


def _box_geometry_change(prior: Box, current: Box, domain: Box, options: BoxSsoOptions) -> float:
    """Return the exploration convergence metric between two accepted boxes.

    Without ``BoxSsoOptions.geometry_change``, the metric is the largest endpoint change in
    unit coordinates of the design space: ``max(abs(unit(prior) - unit(current)))`` over both
    bounds of every variable. Otherwise the metric is ``options.geometry_change(prior,
    current)``.

    Parameters
    ----------
    prior, current : Box
        Accepted box before and after one exploration batch.
    domain : Box
        Design space that defines the unit coordinates.
    options : BoxSsoOptions
        Supplies the optional custom metric.

    Returns
    -------
    float
        Finite nonnegative geometry change.

    Raises
    ------
    ValueError
        If the custom metric does not return a finite nonnegative real scalar.

    Notes
    -----
    The default metric divides each endpoint change by the design-space width of its variable,
    so one tolerance applies to variables with different units. A custom metric can state
    convergence in problem terms, for example a relative volume change. A custom metric passes
    extra settings through a closure or :func:`functools.partial`.
    """
    if options.geometry_change is None:
        return float(
            np.max(
                np.abs(
                    domain.unit_coordinates(prior.as_array())
                    - domain.unit_coordinates(current.as_array())
                )
            )
        )
    raw = np.asarray(options.geometry_change(prior, current))
    if raw.ndim != 0 or raw.dtype.kind not in "iuf":
        raise ValueError("geometry_change must return a finite nonnegative real scalar")
    change = float(raw)
    if not np.isfinite(change) or change < 0:
        raise ValueError("geometry_change must return a finite nonnegative real scalar")
    return change


def _box_iteration_converged(
    phase: OptimizationPhase,
    geometry_change: float | None,
    successful: bool,
    purity: float,
    options: BoxSsoOptions,
) -> bool:
    """Evaluate the configured phase-specific convergence policy.

    Exploration converges when the iteration is successful, purity reaches
    ``exploration_purity``, and the geometry change (see :func:`_box_geometry_change`) is at
    most ``exploration_geometry_tolerance``. Consolidation converges when the iteration is
    successful and purity reaches ``consolidation_purity``. A fixed iteration count for the
    phase disables convergence.

    Parameters
    ----------
    phase : OptimizationPhase
        Current phase.
    geometry_change : float | None
        Geometry change of an accepted exploration batch, or ``None`` when no comparison ran.
        ``None`` cannot certify exploration convergence.
    successful : bool
        True when the iteration kept its sample (no rollback) and its trimming search, if it
        ran, completed within the pass cap.
    purity : float
        Acceptable share of the evaluated samples, in ``[0, 1]``.
    options : BoxSsoOptions
        Convergence thresholds and fixed-iteration switches.

    Returns
    -------
    bool
        True when the phase has converged.
    """

    if phase is OptimizationPhase.EXPLORATION:
        return (
            not options.fixed_exploration_iterations
            and successful
            and geometry_change is not None
            and purity >= options.exploration_purity
            and geometry_change <= options.exploration_geometry_tolerance
        )
    return (
        successful
        and not options.fixed_consolidation_iterations
        and (purity >= options.consolidation_purity)
    )


def _end_box_leanness(
    current: Box,
    last_data: tuple[FloatArray, DesignLabels] | None,
    options: BoxSsoOptions,
    rng: np.random.Generator,
    orderer: Callable[..., np.ndarray],
) -> tuple[Box, float | None]:
    """Apply the optional final leanness pass when the last sample is valid, and time it.

    Parameters
    ----------
    current : Box
        Final candidate box.
    last_data : tuple[FloatArray, DesignLabels] | None
        Last evaluated samples and labels, or ``None`` when no valid sample exists.
    options : BoxSsoOptions
        Leanness policy, ``leanness_order``, and trimming slack.
    rng : numpy.random.Generator
        Generator passed to the order function.
    orderer : callable
        Removal-order function of leanness.

    Returns
    -------
    box : Box
        Lean box for ``ALWAYS`` or ``END_ONLY`` with a valid last sample; otherwise
        ``current``.
    seconds : float or None
        Wall-clock seconds of the pass, including its removal order, or ``None`` when the
        pass did not run.
    """

    if (
        options.apply_leanness not in (LeannessPolicy.ALWAYS, LeannessPolicy.END_ONLY)
        or last_data is None
    ):
        return current, None
    start = perf_counter()
    samples, labels = last_data
    lean_order = orderer(
        ~labels.is_useful,
        labels.score,
        mode=options.leanness_order,
        rng=rng,
    )
    lean = make_box_lean(
        samples,
        labels.is_acceptable_and_useful,
        lean_order,
        current,
        slack=options.trimming_slack,
    )
    return lean, perf_counter() - start


def optimize_box(
    evaluator: DesignEvaluator | Callable[[FloatArray], object],
    initial_box: Box | ArrayLike,
    design_space: Box,
    *,
    options: BoxSsoOptions | None = None,
    rng: np.random.Generator | int | None = None,
) -> BoxOptimizationResult:
    """Approximate a box-shaped solution space by stochastic growth and trimming.

    Stochastic growth and trimming use random samples to estimate the acceptable region.
    Leanness removes unsupported boundaries while preserving the kept evaluated designs.

    Parameters
    ----------
    evaluator : DesignEvaluator or callable
        Evaluates a design matrix with one sample per row and returns a value accepted by
        :func:`designoptpy.core.coerce_evaluation`.
    initial_box : Box or array-like
        Initial viable design or hyperrectangle.  A point has shape ``(n_variables,)``. A
        two-row array has shape ``(2, n_variables)`` with lower and upper bounds in the rows.
    design_space : Box
        Outer domain that bounds exploration.
    options : BoxSsoOptions, optional
        Sampling schedules, stopping rules, retention flags, and strategy
        configured functions.  Defaults to :class:`BoxSsoOptions`.
    rng : numpy.random.Generator | int | None
        Random number generator (RNG) of the run, converted once by
        ``numpy.random.default_rng``. A Generator is used directly and advances. An integer seed
        creates a new generator, so equal seeds reproduce the run. None draws fresh
        operating-system entropy. The options hold no random state; this keyword is the only
        source of randomness.

    Returns
    -------
    BoxOptimizationResult
        Final ``candidate_box`` together with the reproducibility state, the requested and
        effective options, the optional evaluator snapshot, and an ordered
        exploration/consolidation trace.

    Raises
    ------
    ValueError
        If bounds or configured function outputs have invalid shapes/values, or a strategy
        violates its documented input and result rules.

    Notes
    -----
    Exploration grows before sampling; consolidation samples the current box.
    Both phases default to fixed iteration counts, subject to other stopping
    conditions and evaluation caps. A phase admits a scheduled batch only when the whole
    batch fits every remaining evaluation cap; otherwise that phase stops. Disable the
    corresponding fixed switch to permit convergence stopping. Exploration then needs a
    successful trim, configured purity, and a sufficiently small geometry change: the
    largest normalized endpoint change, or ``BoxSsoOptions.geometry_change``. Consolidation
    can stop when a suitable sample meets its purity threshold, before trimming. Such a
    batch skips ordinary trimming, but iteration leanness still applies under
    ``LeannessPolicy.ALWAYS``.

    An iteration with no acceptable, useful, or jointly acceptable/useful
    point rolls back to the previous candidate. During adaptive exploration,
    purity below ``minimum_purity_reset`` also retains prior geometry.
    Each exploration batch then updates the growth rate once. A rollback reduces it. An
    accepted batch adapts it from purity and the normalized geometric volumes of the
    grown and accepted boxes (see :class:`GrowthRateUpdate`).
    Optional leanness removes unsupported boundaries without changing the
    retained useful sample set. After final leanness, the run checks that the returned box
    still contains an acceptable and useful row of the latest accepted batch. A run that
    evaluated a batch and keeps no such witness reports ``no-valid-sample``. Finite sample
    evidence does not certify requirements throughout the returned box.

    The result keeps every triggered stopping reason in ``termination_reasons``, in the
    :class:`SsoTerminationReason` priority, and ``termination_reason`` is the first one.
    For example, a final consolidation batch that meets ``consolidation_purity`` reports
    ``consolidation-complete`` also with fixed consolidation iterations. A cap that refuses
    the first batch reports ``not-run`` with ``evaluation-limit`` second.
    """

    config = BoxSsoOptions() if options is None else options
    generator = np.random.default_rng(rng)
    initial = coerce_box(initial_box)
    if initial.dimension != design_space.dimension:
        raise ValueError("initial_box and design_space dimensions differ")
    if np.any(initial.lower < design_space.lower) or np.any(initial.upper > design_space.upper):
        raise ValueError("initial_box must lie within design_space")
    run_start = perf_counter()
    initial_state = copy.deepcopy(generator.bit_generator.state)
    # The run record states the executed options next to the requested ones.
    effective_options = config.effective_options()
    # The snapshot records evaluator values before the first batch, also when no batch runs.
    evaluator_snapshot = (
        None if config.evaluator_snapshot is None else config.evaluator_snapshot(evaluator)
    )
    measure_fn = box_measure_volume if config.measure is None else config.measure
    sampler = sample_box if config.sampler is None else config.sampler
    orderer = trimming_order if config.trimming_orderer is None else config.trimming_orderer
    lean_orderer = trimming_order if config.leanness_orderer is None else config.leanness_orderer
    trimmer = trim_box if config.trimmer is None else config.trimmer
    current = initial
    current_measure = _measure_value(measure_fn, current, 1.0)
    # With adaptive growth, every executed rate lies inside its bounds, also the first one.
    rate = (
        _clip_growth_rate(config.growth_rate, config)
        if config.adaptive_growth
        else config.growth_rate
    )
    records: list[BoxIterationRecord] = []
    # Stopping facts of the run. The status is classified from them after the loops, in the
    # SsoTerminationReason priority (_classify_termination). Box trims have no unavailable
    # geometry, so an incomplete box trim is a work limit.
    incomplete_trim_reason: SsoTerminationReason | None = None
    exploration_converged = False
    # Purity of the last evaluated consolidation batch met consolidation_purity.
    consolidation_purity_satisfied = False
    invalid_consolidation_sample = False
    # Evaluated rows of each phase, and which evaluation cap refused a scheduled batch.
    total_evaluations = 0
    phase_evaluations = {OptimizationPhase.EXPLORATION: 0, OptimizationPhase.CONSOLIDATION: 0}
    total_cap_refused = False
    phase_cap_refused = {
        OptimizationPhase.EXPLORATION: False,
        OptimizationPhase.CONSOLIDATION: False,
    }
    # Facts of the operation summary that the termination reasons do not keep: the evaluated
    # batches of each phase, the joint count of the latest evaluated batch, an early stop of
    # consolidation, and a trimming search that stopped at its pass cap.
    phase_batches = {OptimizationPhase.EXPLORATION: 0, OptimizationPhase.CONSOLIDATION: 0}
    last_joint_count: int | None = None
    consolidation_converged = False
    trimming_search_incomplete = False
    # Latest accepted evaluated rows: the evidence of final leanness and of the witness check.
    last_leanness_data: tuple[FloatArray, DesignLabels] | None = None
    # Iteration limits come only from the iteration options; evaluation caps only cap.
    exploration_iterations, consolidation_iterations = config.phase_iterations()

    for phase, maximum in (
        (OptimizationPhase.EXPLORATION, exploration_iterations),
        (OptimizationPhase.CONSOLIDATION, consolidation_iterations),
    ):
        phase_cap = (
            config.maximum_exploration_evaluations
            if phase is OptimizationPhase.EXPLORATION
            else config.maximum_consolidation_evaluations
        )
        for iteration in range(maximum):
            start_total = perf_counter()
            # Whole-batch admission: a phase admits its scheduled batch only when the whole
            # batch fits every remaining evaluation cap. A truncated batch could accept a
            # grown box from very few rows, so the phase stops instead.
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
                before = grow_box(current, design_space, rate)
                grow_time = perf_counter() - start
            else:
                before = current
            start = perf_counter()
            samples = _points(
                sampler(before, requested, generator), before.dimension, "sampler samples"
            )
            generate_time = perf_counter() - start
            if samples.shape[0] != requested:
                raise ValueError("sampler returned invalid samples")
            if np.any(samples < before.lower) or np.any(samples > before.upper):
                raise ValueError("sampler samples must lie within candidate bounds")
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
            acceptable_count = int(np.count_nonzero(labels.is_acceptable))
            useful_count = int(np.count_nonzero(labels.is_useful))
            joint_count = int(np.count_nonzero(labels.is_acceptable_and_useful))
            purity = acceptable_count / requested if requested else 0.0
            useful_fraction = useful_count / requested if requested else 0.0
            count_time = perf_counter() - start
            last_joint_count = joint_count
            if config.allows_logging(logging.DEBUG):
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
            measure_before = _measure_value(measure_fn, before, useful_fraction)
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
            # Growth-rate policy, once per exploration batch, right after the rollback
            # decision. The update compares the normalized geometric volumes of the grown and
            # the accepted box, independent of the configured measure: its formula assumes
            # that purity times volume estimates the acceptable volume.
            next_rate = rate
            growth_rate_update: GrowthRateUpdate | None = None
            growth_rate_after_rollback: float | None = None
            if phase is OptimizationPhase.EXPLORATION:
                start = perf_counter()
                next_rate, growth_rate_update = _update_growth_rate(
                    rate,
                    rollback,
                    purity,
                    _normalized_geometric_volume(before, design_space),
                    _normalized_geometric_volume(current, design_space),
                    current.dimension,
                    config,
                )
                if growth_rate_update is GrowthRateUpdate.REDUCED_AFTER_ROLLBACK:
                    growth_rate_after_rollback = next_rate
                adapt_time = perf_counter() - start
            if rollback and config.allows_logging(logging.WARNING):
                _LOGGER.warning(
                    "box SSO %s iteration %d kept the prior box because the "
                    "sample was unsuitable for trimming%s",
                    phase.value,
                    iteration + 1,
                    ""
                    if growth_rate_after_rollback is None
                    else f"; the growth rate is reduced to {growth_rate_after_rollback:g}",
                )
            purity_satisfied = (
                phase is OptimizationPhase.CONSOLIDATION
                and purity >= config.consolidation_purity
                and not rollback
            )
            if phase is OptimizationPhase.CONSOLIDATION:
                # The last evaluated consolidation batch decides consolidation-complete, also
                # with fixed iterations, where purity does not stop the run.
                consolidation_purity_satisfied = purity_satisfied
            if not rollback:
                last_leanness_data = (samples, labels)
            trimming_result = None
            trim_times = _BoxTrimTimes()
            if purity_satisfied:
                # Purity skips ordinary trimming, not leanness: under ALWAYS, the pure batch
                # still removes boundaries that no acceptable and useful row supports.
                after, measure_after = current, measure_before
                if config.apply_leanness is LeannessPolicy.ALWAYS:
                    after, measure_after, trim_times = _apply_box_leanness(
                        samples, labels, current, config, generator, measure_fn, lean_orderer
                    )
            else:
                trimming_result, trim_times = _trim_box_candidate(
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
                    measure_before,
                    lean_orderer,
                )
                after = trimming_result.candidate_box
                measure_after = trimming_result.measure
            # A rolled-back or invalid batch cannot converge, so its convergence test does not
            # run and its time stays None.
            geometry_change: float | None = None
            converged = False
            convergence_time: float | None = None
            if not rollback:
                start = perf_counter()
                # The boundary comparison serves exploration convergence, so it runs for an
                # accepted exploration batch when convergence stopping is enabled. The
                # save_geometry_change diagnostic also runs it under fixed iterations; that
                # extra comparison changes no decision.
                geometry_change = (
                    _box_geometry_change(current, after, design_space, config)
                    if phase is OptimizationPhase.EXPLORATION
                    and (not config.fixed_exploration_iterations or config.save_geometry_change)
                    else None
                )
                converged = _box_iteration_converged(
                    phase,
                    geometry_change,
                    trimming_result is None or trimming_result.search_complete is not False,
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
                # The pre-trim measure always runs; the lean-box measure joins it when
                # iteration leanness ran.
                measure=(
                    measure_time
                    if trim_times.measure is None
                    else measure_time + trim_times.measure
                ),
                trimming_order=trim_times.trimming_order,
                trim=trim_times.trim,
                leanness=trim_times.leanness,
                convergence=convergence_time,
                total=perf_counter() - start_total,
            )
            records.append(
                _record(
                    phase,
                    rate if phase is OptimizationPhase.EXPLORATION else None,
                    samples,
                    evaluation_data,
                    labels,
                    before,
                    after,
                    measure_before,
                    measure_after,
                    config,
                    timings,
                    trimming_result if not rollback else None,
                    growth_rate_update=growth_rate_update,
                    growth_rate_after_rollback=growth_rate_after_rollback,
                    geometry_change=geometry_change,
                )
            )
            if config.allows_logging(logging.INFO):
                _LOGGER.info(
                    "box SSO %s iteration %d: purity=%.6g measure=%.6g",
                    phase.value,
                    iteration + 1,
                    purity,
                    measure_after,
                )
            rate = next_rate
            if not rollback:
                current, current_measure = after, measure_after
            elif phase is OptimizationPhase.CONSOLIDATION:
                invalid_consolidation_sample = True
            if converged:
                # Each phase sets only its own fact, so a consolidation stop keeps the
                # exploration convergence that came before it.
                if phase is OptimizationPhase.EXPLORATION:
                    exploration_converged = True
                else:
                    consolidation_converged = True
                break
            if trimming_result is not None and trimming_result.search_complete is False:
                # A box search is incomplete only when the pass cap stopped it.
                incomplete_trim_reason = SsoTerminationReason.WORK_LIMIT
                trimming_search_incomplete = True
            if invalid_consolidation_sample:
                break
    # Final processing: final leanness, the witness check, the stop classification, and the
    # final measure. FinalizationTimings keeps its seconds apart from the iteration records.
    finalization_start = perf_counter()
    current, final_leanness_seconds = _end_box_leanness(
        current,
        last_leanness_data,
        config,
        generator,
        lean_orderer,
    )
    # Retained-evidence check: a witness is an acceptable and useful row of the latest
    # accepted batch inside the returned box. It is sampled evidence, not a proof of
    # feasibility at unsampled designs.
    has_useful_retained_evidence = False
    if last_leanness_data is not None:
        witness_samples, witness_labels = last_leanness_data
        has_useful_retained_evidence = bool(
            np.any(witness_labels.is_acceptable_and_useful & current.contains(witness_samples))
        )
    # Classify the stop from the facts in the SsoTerminationReason priority: not-run, a missing
    # witness, consolidation purity, exploration convergence, work limits and incomplete
    # trims, then the evaluation caps and the iteration limit. Every triggered reason stays
    # in termination_reasons.
    termination_reasons = _classify_termination(
        config,
        exploration_evaluations=phase_evaluations[OptimizationPhase.EXPLORATION],
        consolidation_evaluations=phase_evaluations[OptimizationPhase.CONSOLIDATION],
        has_consolidation_phase=consolidation_iterations > 0,
        invalid_sample_stopped_run=invalid_consolidation_sample,
        has_useful_retained_evidence=has_useful_retained_evidence,
        consolidation_purity_satisfied=consolidation_purity_satisfied,
        exploration_converged=exploration_converged,
        work_stop_reason=None,
        incomplete_trim_reason=incomplete_trim_reason,
        total_cap_refused=total_cap_refused,
        exploration_cap_refused=phase_cap_refused[OptimizationPhase.EXPLORATION],
        consolidation_cap_refused=phase_cap_refused[OptimizationPhase.CONSOLIDATION],
    )
    termination_reason = termination_reasons[0]
    if (
        termination_reason is SsoTerminationReason.NO_VALID_SAMPLE
        and all(record.number_acceptable_designs == 0 for record in records)
        and config.allows_logging(logging.WARNING)
    ):
        _LOGGER.warning(
            "box SSO found no acceptable sampled design in any iteration; "
            "check that the initial design satisfies the requirements"
        )
    final_measure = _available_measure(measure_fn, current)
    finalization_end = perf_counter()
    return BoxOptimizationResult(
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
        candidate_box=current,
        termination_reason=termination_reason,
        termination_reasons=termination_reasons,
        final_measure=final_measure,
    )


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
        space evaluated with the configured measure function; a zero-measure
        design space yields unavailable ``NaN`` values. A non-finite design-space measure makes
        the normalized measures ``None``, and the completed run stays available. Interval sizes
        are normalized by the design-space side lengths.  Times are in seconds.

    Notes
    -----
    ``measure_before_trim`` uses the sampled useful fraction. Ordinary trimming reports
    ``measure_after_trim`` with the viable fraction among retained inside rows. After
    leanness, the measure uses the useful fraction among rows inside the lean box.
    The fractions differ because trimming ranks cuts, while the optimizer measures the
    useful part of the solution space.

    Change ratios divide each iteration by its predecessor. A ratio after a zero or nonfinite
    predecessor, or with a nonfinite quotient, is NaN. The first iteration has a zero
    predecessor, so the leading entry is NaN.
    """

    records = result.iterations
    options = result.options
    configured = options.measure if isinstance(options, BoxSsoOptions) else None
    measure_fn = box_measure_volume if configured is None else configured
    full = _available_measure(measure_fn, result.design_space)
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
    scale = np.where(design_space_intervals != 0.0, design_space_intervals, np.nan)
    return BoxRunMetrics(
        **_common_metric_fields(records, full),
        final_measure=result.final_measure,
        interval_size_before_trim=interval_before,
        normalized_interval_size_before_trim=interval_before / scale,
        interval_size_after_trim=interval_after,
        normalized_interval_size_after_trim=interval_after / scale,
        ratio_interval_size_change_before_trim=_change_ratio(interval_before),
        ratio_interval_size_change_after_trim=_change_ratio(interval_after),
    )
