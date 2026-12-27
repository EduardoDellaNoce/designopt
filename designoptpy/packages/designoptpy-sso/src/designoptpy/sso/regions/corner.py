# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Corner-removal candidate regions: a design box without open corner orthants.

An orthant extends from an anchor point in one selected direction on every coordinate axis. A
:class:`CornerCut` removes the open orthant given by its anchor and one Boolean direction per
axis, so its boundary faces stay in the region. A :class:`CornerRemovalRegion` is the
intersection of the design bounds and an envelope box, without the removed orthants. The
region need not be convex. The :mod:`designoptpy.sso.regions.base` module docstring defines the
envelope, the pending region, and the uninitialized region.

Partition certificate
---------------------
Corner membership can change only at an anchor coordinate. Along each axis, the knots (the box
limits and the interior anchor coordinates) and the open intervals between them split the box
into product pieces of constant membership: cell interiors, faces, edges, and points. One
representative point per piece is therefore an exact membership certificate, without
tolerances. The redundancy proofs use this certificate. The exact measure and the search for
the tight sampling box use the same knots.

Redundancy
----------
A cut is redundant when the other cuts remove every point that it removes. Removing a
redundant cut does not change the region, and keeping it is always safe.

- Dominance check (:func:`prune_corner_cuts`). Of two cuts with the same direction, the one
  with the smaller signed anchor contains the other. This exact comparison needs no partition.
- Partition proof. A cut is redundant when every representative that it removes is also
  removed by another kept cut. When the full partition is too large, a local proof partitions
  the orthant of one cut at the anchors of its most overlapping neighbors. A proof that does
  not finish within its work limit keeps the cut. Finite evidence never proves redundancy.

The measure is exact when the anchor-coordinate cells fit a cap: the sum of the volumes of the
cells that no cut removes. Otherwise it is a repeatable Monte Carlo estimate.

Trimming proposals (:func:`corner_removal_candidates`) construct candidate corner cuts that
remove a rejected row, and their removal masks, from labeled samples.

Supported numeric domain: ordinary engineering magnitudes in double precision, with plain
formulas. The :mod:`designoptpy.sso.regions` docstring lists the errors outside it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache, reduce
from itertools import product
from math import fsum, prod

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import deficit_to_label_score
from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    as_float_array,
    as_vector,
    read_only_array,
)
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box, grow_box
from designoptpy.core.validation import validate_integer

from ._planar_geometry import face_limited_steps, unit_directions
from .base import (
    MEASURE_ESTIMATION_SEED,
    MeasureEstimate,
    RegionClassification,
    RegionDefinition,
    TrimmingGeometryUnavailableError,
    _binary_labels,
    _estimate_measure,
    _extreme_evidence,
    _inside_evidence_box,
    _measure_property_count,
    _points,
    _strict_logical,
    _validate_contained_box,
    _validate_region_fields,
    _with_geometric_labels,
)
from .trimming import CornerTrimmingOptions, _check_candidate_count, _proposal_inputs


@dataclass(frozen=True, slots=True, eq=False)
class CornerCut(ImmutableArrayRecord):
    """One removed open orthant, stored by its anchor and per-axis direction.

    The cut removes a point only when every directed coordinate inequality holds: True
    requires ``point[j] > anchor[j]`` and False requires ``point[j] < anchor[j]``. A point
    with equality on any axis stays. For anchor ``(2, 5)`` and direction ``(True, False)``, the
    cut removes the points with ``x > 2`` and ``y < 5``. The fields are read-only copies.

    Attributes
    ----------
    anchor : FloatArray
        Finite anchor with shape ``(dimension,)``, at least one entry.
    corner_direction : BoolArray
        Boolean direction with the shape of ``anchor``: True removes above the anchor, False
        below it.

    Raises
    ------
    TypeError
        ``corner_direction`` is not Boolean.
    ValueError
        ``anchor`` is empty or not finite, or the shapes differ.
    """

    anchor: FloatArray
    corner_direction: BoolArray

    def __post_init__(self) -> None:
        """Validate the fields and store read-only copies."""
        anchor = as_vector(self.anchor, name="anchor")
        direction = np.asarray(self.corner_direction)
        if direction.dtype != np.bool_:
            raise TypeError("corner_direction must contain only Boolean values")
        if not anchor.size or direction.ndim != 1 or direction.shape != anchor.shape:
            raise ValueError("corner cut arrays must be equal one-dimensional vectors")
        object.__setattr__(self, "anchor", anchor)
        object.__setattr__(self, "corner_direction", direction)
        ImmutableArrayRecord.__post_init__(self)

    @classmethod
    def _from_checked(cls, anchor: FloatArray, corner_direction: BoolArray) -> CornerCut:
        """Return a cut from read-only vectors that already passed the checks of the constructor.

        Proposal generation checks all cuts of one target together. This path skips the per-cut
        checks and copies; each field holds the numbers that the constructor would store.

        Parameters
        ----------
        anchor : FloatArray
            Read-only finite nonempty float vector.
        corner_direction : BoolArray
            Read-only Boolean vector with the shape of ``anchor``.

        Returns
        -------
        CornerCut
            Cut that stores the supplied vectors without copying them.
        """
        cut = object.__new__(cls)
        object.__setattr__(cut, "anchor", anchor)
        object.__setattr__(cut, "corner_direction", corner_direction)
        return cut

    @property
    def signed_anchor(self) -> FloatArray:
        """Return the anchor after orienting every axis of the orthant toward larger values.

        Each coordinate is ``anchor[j]`` where the direction is True and ``-anchor[j]``
        elsewhere. The cut removes a point whose oriented coordinates all exceed this vector.
        """

        return np.where(self.corner_direction, self.anchor, -self.anchor)


#: Most directed differences in one block of :meth:`CornerRemovalRegion.classify`. The limit
#: bounds the temporary memory of one block; it changes only time and memory, not a label.
_CLASSIFY_BLOCK_ENTRIES = 2**21

#: Most row-cut-coordinate comparisons in one chunk of :func:`_corner_removed_rows`. The limit
#: bounds the temporary Boolean array of one chunk; it changes only time and memory, not a label.
_REMOVAL_BLOCK_ENTRIES = 2**12


def prune_corner_cuts(cuts: Sequence[CornerCut]) -> tuple[CornerCut, ...]:
    """Remove duplicate or dominated corner orthants while preserving order.

    Parameters
    ----------
    cuts : Sequence[CornerCut]
        Selected corner cuts in input order.

    Returns
    -------
    tuple[CornerCut, ...]
        Nonredundant corner cuts in stable input order.

    Notes
    -----
    Cuts with equal directions remove open orthants. A smaller signed anchor removes every point
    removed by a larger signed anchor. The function keeps only the undominated anchors for
    each direction, and the first of equal anchors.
    The comparison is exact, so it uses no tolerance.
    Cuts with other directions cannot dominate each other, so the function groups the cuts by
    direction and compares the signed anchors of each group pairwise in one array comparison.
    The result equals that of testing each cut in input order against the cuts retained so far:
    dominance is transitive, so a dominated cut always meets a retained cut that contains it,
    and an equal anchor never removes the first one.
    """

    selected = tuple(cuts)
    keep = np.ones(len(selected), dtype=bool)
    # Only cuts with equal directions can dominate each other.
    groups: dict[tuple[int, bytes], list[int]] = {}
    for index, cut in enumerate(selected):
        direction = cut.corner_direction
        groups.setdefault((direction.size, direction.tobytes()), []).append(index)
    for members in groups.values():
        if len(members) < 2:
            continue
        direction = selected[members[0]].corner_direction
        anchors = np.stack([selected[index].anchor for index in members])
        signed = np.where(direction, anchors, -anchors)
        positions = np.arange(len(members))
        dropped = np.zeros(len(members), dtype=bool)
        # Chunks of containing cuts bound the cuts-by-cuts-by-coordinates comparison.
        step = max(1, _CLASSIFY_BLOCK_ENTRIES // signed.size)
        for start in range(0, len(members), step):
            block = signed[start : start + step]
            # contains[i, j]: cut i of the chunk removes every point that cut j removes.
            contains = np.all(block[:, None, :] <= signed[None, :, :], axis=2)
            # contained[i, j]: cut j removes every point that cut i of the chunk removes.
            contained = np.all(signed[None, :, :] <= block[:, None, :], axis=2)
            earlier = positions[start : start + step, None] < positions[None, :]
            # Cut j leaves when another cut contains it strictly, or equally and comes first.
            dropped |= np.any(contains & (~contained | earlier), axis=0)
        keep[np.asarray(members)[dropped]] = False
    return tuple(cut for cut, kept in zip(selected, keep, strict=True) if kept)


def _corner_grid_removal(cut: CornerCut, axes: Sequence[FloatArray]) -> BoolArray:
    """Return which points of a product grid lie inside the open orthant that ``cut`` removes.

    Parameters
    ----------
    cut : CornerCut
        Anchor and Boolean direction of the removed orthant.
    axes : sequence of FloatArray
        One coordinate vector per axis. The grid holds every combination of one value per axis.

    Returns
    -------
    BoolArray, shape (len(axes[0]), ..., len(axes[-1]))
        True for a grid point strictly inside the removed orthant. Flattening in C order gives
        the grid points in the order of :func:`numpy.unravel_index`.

    Notes
    -----
    A grid point lies in the orthant exactly when each of its coordinates lies on the removed
    side of the anchor coordinate. The function therefore compares each axis vector once with
    the anchor (``axis > a`` or ``axis < a``) and combines the axis tests with a broadcast
    logical AND. It forms no coordinate matrix. The test compares coordinates instead of
    forming the directed differences. For finite values, a rounded difference ``x - a`` has the
    sign of the exact difference, so the labels equal those of the differences bit for bit.
    """
    removed = np.ones(tuple(axis.size for axis in axes), dtype=bool)
    for dimension, (axis, anchor, toward_larger) in enumerate(
        zip(axes, cut.anchor, cut.corner_direction, strict=True)
    ):
        side = axis > anchor if toward_larger else axis < anchor
        view = [1] * len(axes)
        view[dimension] = axis.size
        removed &= side.reshape(view)
    return removed


def _corner_removed_rows(
    points: FloatArray, anchors: FloatArray, directions: BoolArray
) -> BoolArray:
    """Return the rows that at least one open corner orthant removes, with comparisons only.

    Parameters
    ----------
    points : FloatArray, shape (n_points, n_variables)
        Rows to test.
    anchors : FloatArray, shape (n_cuts, n_variables)
        Anchors of the removed orthants.
    directions : BoolArray, shape (n_cuts, n_variables)
        Orthant directions. True means that the orthant extends toward larger values of that
        coordinate.

    Returns
    -------
    BoolArray, shape (n_points,)
        True for a row strictly inside at least one removed orthant.

    Notes
    -----
    The labels equal those of the directed differences that :meth:`CornerRemovalRegion.classify`
    scores, bit for bit, but the function computes no difference. It groups the cuts by their
    direction pattern. Inside a group, it flips the sign of each coordinate where the orthant
    extends toward smaller values, because ``x < a`` holds exactly when ``-x > -a``; a sign flip
    is exact. Every cut of the group then removes the rows with all oriented coordinates above
    its oriented anchor.

    The cuts of a group are tested in chunks, one comparison with axes (rows, cuts,
    coordinates) per chunk, bounded by :data:`_REMOVAL_BLOCK_ENTRIES`; large row sets get one
    cut per chunk. Each chunk tests only the rows that no earlier chunk removed. This saves the
    most where many rows lie in removed orthants, such as the grid of a face search.
    """
    removed = np.zeros(points.shape[0], dtype=bool)
    if anchors.shape[0] == 0 or points.shape[0] == 0:
        return removed
    patterns, groups = np.unique(directions, axis=0, return_inverse=True)
    groups = groups.reshape(-1)
    remaining = np.arange(points.shape[0])
    for group, pattern in enumerate(patterns):
        signs = np.where(pattern, 1.0, -1.0)
        oriented = points[remaining] * signs
        oriented_anchors = anchors[groups == group] * signs
        chunk = max(1, _REMOVAL_BLOCK_ENTRIES // oriented.size)
        for start in range(0, oriented_anchors.shape[0], chunk):
            block = oriented_anchors[start : start + chunk]
            # A row is hit when it lies above every oriented coordinate of one cut of the block.
            hit = np.any(np.all(oriented[:, None, :] > block[None, :, :], axis=2), axis=1)
            if not np.any(hit):
                continue
            removed[remaining[hit]] = True
            remaining = remaining[~hit]
            if remaining.size == 0:
                return removed
            oriented = oriented[~hit]
    return removed


def _corner_partition_axes(
    bounds: Box, cuts: Sequence[CornerCut], extra_knots: FloatArray | None = None
) -> list[FloatArray]:
    """Return one representative coordinate for every interval and knot of each axis.

    The knots of an axis are the domain limits, the rows of ``extra_knots``, and every cut
    anchor coordinate strictly inside the domain. The representatives are the sorted knots
    and the midpoints between neighboring knots.

    Parameters
    ----------
    bounds : Box
        Domain whose limits are knots on every axis.
    cuts : sequence of CornerCut
        Cuts whose interior anchor coordinates are knots.
    extra_knots : FloatArray, optional
        Additional knots with one column per coordinate, such as proposal-box limits.

    Returns
    -------
    list of FloatArray
        One sorted coordinate vector per axis.

    Notes
    -----
    Every piece of the partition certificate (see the module docstring) contains exactly one
    grid point of these representatives.
    """
    extra = np.empty((0, bounds.dimension)) if extra_knots is None else extra_knots
    axes = []
    for dimension in range(bounds.dimension):
        knots = np.unique(
            np.r_[
                bounds.lower[dimension],
                bounds.upper[dimension],
                extra[:, dimension],
                [
                    cut.anchor[dimension]
                    for cut in cuts
                    if bounds.lower[dimension] < cut.anchor[dimension] < bounds.upper[dimension]
                ],
            ]
        )
        axes.append(np.sort(np.r_[knots, knots[:-1] / 2.0 + knots[1:] / 2.0]))
    return axes


_PROOF_BATCH_SIZE = 16384
"""Number of grid points that the sampling-box face search classifies together.

The batch bounds the temporary coordinate storage of one slice test. It changes only time and
memory, not the sampling box.
"""


def _exact_corner_measure(
    envelope: Box, cuts: Sequence[CornerCut], maximum_cells: int
) -> float | None:
    """Return the exact measure of a box without open corner orthants, or None.

    The envelope is split at every anchor coordinate strictly inside it. The measure is the
    sum of the volumes of the resulting cells that no cut removes.

    Parameters
    ----------
    envelope : Box
        Finite box that contains the region.
    cuts : sequence of CornerCut
        Open removed orthants in the box coordinates.
    maximum_cells : int
        Nonnegative cap on the number of cells. Zero always selects the estimate.

    Returns
    -------
    float or None
        Nonnegative measure. A flat envelope has measure zero. ``None`` when the cells exceed
        ``maximum_cells``, or when a cell width, a width product, or the sum underflows or
        overflows. The caller then uses the Monte Carlo estimate.

    Notes
    -----
    Every corner inequality is constant inside a cell, so a cut removes a whole cell or none
    of it. An orthant toward larger values removes the cell when the cell lower end is at or
    above its anchor. An orthant toward smaller values removes the cell when the cell upper
    end is at or below its anchor. The cell boundaries have zero measure, so the open and the
    closed form of a cell give the same value. The exact value has the same expectation as the
    Monte Carlo estimate and has no sampling error. The sum uses :func:`math.fsum`, so the
    rounding does not grow with the cell count.
    """
    if maximum_cells == 0:
        return None
    if np.any(envelope.lengths == 0):
        return 0.0
    knots = []
    count = 1
    for dimension in range(envelope.dimension):
        low, high = envelope.lower[dimension], envelope.upper[dimension]
        inner = [cut.anchor[dimension] for cut in cuts if low < cut.anchor[dimension] < high]
        knots.append(np.unique(np.r_[low, high, inner]))
        count *= knots[-1].size - 1
        if count > maximum_cells:
            return None
    with np.errstate(over="ignore", under="ignore"):
        widths = [np.diff(axis) for axis in knots]
        # Broadcast the axis widths into one volume per cell.
        volumes = reduce(np.multiply, np.ix_(*widths))
    if not np.all(np.isfinite(volumes)) or np.any(volumes == 0):
        return None
    removed = np.zeros(volumes.shape, dtype=bool)
    for cut in cuts:
        # On each axis the removed cells form one contiguous range, because the knots are sorted:
        # toward larger values, the cells whose lower knot is at or above the anchor; toward
        # smaller values, the cells whose upper knot is at or below it.
        ranges = tuple(
            slice(int(np.searchsorted(axis[:-1], anchor, side="left")), None)
            if toward_larger
            else slice(0, int(np.searchsorted(axis[1:], anchor, side="right")))
            for axis, anchor, toward_larger in zip(
                knots, cut.anchor, cut.corner_direction, strict=True
            )
        )
        removed[ranges] = True
    try:
        total = fsum(volumes[~removed].tolist())
    except OverflowError:
        return None
    return total if np.isfinite(total) else None


def _detailed_corner_prune(
    cuts: Sequence[CornerCut],
    bounds: Box,
    *,
    maximum_cells: int = 100_000,
    neighbor_count: int = 24,
) -> tuple[CornerCut, ...]:
    """Remove, in input order, each cut that the partition proof shows redundant.

    The proof uses the partition certificate of the module docstring. When the full partition
    exceeds ``maximum_cells``, the local neighbor proof (:func:`_neighbor_corner_prune`) runs
    first, and the full proof runs only if the remaining cuts fit the cap. Every removal has a
    complete proof; an unfinished proof keeps the cut.

    Parameters
    ----------
    cuts : sequence of CornerCut
        Cuts considered for sequential removal.
    bounds : Box
        Domain in which redundancy must hold.
    maximum_cells : int, default=100_000
        Positive cap on the representative count of one full partition.
    neighbor_count : int, default=24
        Maximum neighboring cuts in each local proof. Zero disables local proofs.

    Returns
    -------
    tuple of CornerCut
        Cuts that remain, in input order.

    Notes
    -----
    The proof classifies every representative against every cut once, with
    :func:`_corner_grid_removal`, and counts the kept cuts that remove each representative.
    A cut whose removed representatives all have a count of at least two leaves, and its
    removals leave the counts. This equals testing each cut in turn against the kept others.
    Memory holds one Boolean per representative and cut.
    """
    maximum_cells = validate_integer(maximum_cells, "maximum_cells", minimum=1)
    selected = tuple(cuts)
    axes = _corner_partition_axes(bounds, selected)
    count = int(np.prod([axis.size for axis in axes], dtype=object))
    if count > maximum_cells:
        selected = _neighbor_corner_prune(selected, bounds, maximum_cells, neighbor_count)
        axes = _corner_partition_axes(bounds, selected)
        count = prod(axis.size for axis in axes)
        if count > maximum_cells:
            return selected
    # removed[i, j] is true when cut j removes representative i.
    # Representative i is the grid point with flat index i in C order over ``axes``.
    # Column-major storage keeps the column of each cut contiguous for its write and its test.
    removed = np.empty((count, len(selected)), dtype=bool, order="F")
    for column, cut in enumerate(selected):
        removed[:, column] = _corner_grid_removal(cut, axes).reshape(-1)
    # Number of retained cuts that remove each representative.
    coverage = np.count_nonzero(removed, axis=1)
    keep = np.ones(len(selected), dtype=bool)
    for column in range(len(selected)):
        if np.all(coverage[removed[:, column]] >= 2):
            keep[column] = False
            coverage -= removed[:, column]
    return tuple(cut for cut, kept in zip(selected, keep, strict=True) if kept)


def _neighbor_corner_prune(
    cuts: Sequence[CornerCut], bounds: Box, maximum_cells: int, neighbor_count: int
) -> tuple[CornerCut, ...]:
    """Remove cuts whose removed corners a bounded set of neighboring cuts covers.

    Parameters
    ----------
    cuts : sequence of CornerCut
        Open orthants, tested in input order against the cuts still retained.
    bounds : Box
        Finite domain of the coverage proof.
    maximum_cells : int
        Positive limit on representatives in one local proof.
    neighbor_count : int
        Nonnegative maximum number of overlapping cuts to test. Zero disables this proof.
        A flat proof domain also skips this volume-based neighbor selection.

    Returns
    -------
    tuple of CornerCut
        Cuts that remain, in input order. A cut whose orthant holds no point of the bounds
        also leaves.

    Notes
    -----
    The function ranks the kept neighbors by their overlap fraction with the target orthant.
    Overlap fractions that sum below one cannot cover the orthant, so that case needs no
    partition. Otherwise the function partitions the target orthant at the selected anchors
    and tests every piece. Coverage by a subset of the neighbors proves coverage by all cuts.
    A capped proof keeps the cut. A removal leaves the region unchanged, but later growth can
    differ, because growth moves only the anchors of kept cuts.
    """
    selected = tuple(cuts)
    if neighbor_count == 0 or len(selected) < 2 or np.any(bounds.lengths == 0):
        return selected
    anchors = np.vstack([cut.anchor for cut in selected])
    directions = np.vstack([cut.corner_direction for cut in selected])
    clipped = np.clip(anchors, bounds.lower, bounds.upper)
    lower = np.where(directions, clipped, bounds.lower)
    upper = np.where(directions, bounds.upper, clipped)
    widths = upper - lower
    keep = np.ones(len(selected), dtype=bool)
    for index, cut in enumerate(selected):
        if np.any(widths[index] == 0):
            keep[index] = False
            continue
        other = np.flatnonzero(keep & (np.arange(len(selected)) != index))
        overlap_width = np.maximum(
            np.minimum(upper[other], upper[index]) - np.maximum(lower[other], lower[index]), 0
        )
        overlap = np.prod(overlap_width / widths[index], axis=1)
        order = np.argsort(-overlap, kind="stable")[:neighbor_count]
        if np.sum(overlap[order]) < 1 - 1e-9:
            continue
        neighbors = tuple(selected[int(other[item])] for item in order if overlap[item] > 0)
        axes = _corner_partition_axes(bounds, (cut, *neighbors))
        axes = [
            axis[axis > cut.anchor[j]] if cut.corner_direction[j] else axis[axis < cut.anchor[j]]
            for j, axis in enumerate(axes)
        ]
        count = prod(axis.size for axis in axes)
        if count > maximum_cells:
            continue
        shape = tuple(axis.size for axis in axes)
        # The neighbor set is the same for every batch of this tested cut.
        neighbor_rows = np.asarray([int(other[item]) for item in order if overlap[item] > 0])
        neighbor_anchors = anchors[neighbor_rows].reshape(-1, bounds.dimension)
        neighbor_directions = directions[neighbor_rows].reshape(-1, bounds.dimension)
        covered = True
        for start in range(0, count, 1024):
            rows = np.arange(start, min(start + 1024, count))
            points = np.column_stack(
                [axis[item] for axis, item in zip(axes, np.unravel_index(rows, shape), strict=True)]
            )
            removed = _corner_removed_rows(points, neighbor_anchors, neighbor_directions)
            if not np.all(removed):
                covered = False
                break
        keep[index] = not covered
    return tuple(cut for cut, retained in zip(selected, keep, strict=True) if retained)


def _corner_sampling_box(
    envelope: Box, cuts: Sequence[CornerCut], maximum_points: int
) -> tuple[Box, bool]:
    """Find the coordinate bounds of a box with open corner orthants removed.

    Parameters
    ----------
    envelope : Box
        Finite containing box. Flat intervals are allowed.
    cuts : sequence of CornerCut
        Open removed corners in the box coordinates.
    maximum_points : int
        Positive limit on one slice's grid. A capped slice stops that face conservatively.

    Returns
    -------
    tuple of Box and bool
        The box and whether every slice test completed. A complete search gives the smallest
        containing box. A capped slice test gives a larger containing box and ``False``. An
        empty region returns the input box, because it has no unique smallest box; its
        emptiness proof is complete.

    Notes
    -----
    A lower extremum lies on the envelope face or a lower-direction anchor coordinate.
    Moving a retained coordinate down to the nearest such knot cannot enter a removed corner.
    The analogous rule holds for upper extrema. The function tests candidate faces in order.
    Within a face, the lower grid of its active cuts contains a member exactly when that
    slice is nonempty. Only active cuts can remove its points. The function tests grid rows
    in bounded batches and stops at the first member. A stopped test leaves the face at its
    untested coordinate and cannot exclude a member. This face search changes sampling
    efficiency without changing membership.
    A complete search that starts from its own result returns the same box: the first candidate
    of every face is that face, and its slice holds a member.
    """
    if not cuts:
        return envelope, True
    lower, upper = envelope.lower.copy(), envelope.upper.copy()
    anchors = np.vstack([cut.anchor for cut in cuts])
    directions = np.vstack([cut.corner_direction for cut in cuts])
    complete = True
    for coordinate in range(envelope.dimension):
        for is_lower in (True, False):
            knots = anchors[directions[:, coordinate] != is_lower, coordinate]
            if is_lower:
                candidates = np.unique(
                    np.r_[
                        lower[coordinate],
                        knots[(knots > lower[coordinate]) & (knots <= upper[coordinate])],
                    ]
                )
            else:
                candidates = np.unique(
                    np.r_[
                        upper[coordinate],
                        knots[(knots >= lower[coordinate]) & (knots < upper[coordinate])],
                    ]
                )[::-1]
            found = _first_corner_member_slice(
                lower, upper, coordinate, candidates, anchors, directions, maximum_points
            )
            if found is None:
                return envelope, True
            face, proven = found
            complete &= proven
            if is_lower:
                lower[coordinate] = face
            else:
                upper[coordinate] = face
    return Box(lower, upper), complete


def _first_corner_member_slice(
    lower: FloatArray,
    upper: FloatArray,
    coordinate: int,
    candidates: FloatArray,
    anchors: FloatArray,
    directions: BoolArray,
    maximum_points: int,
) -> tuple[float, bool] | None:
    """Return the first nonempty or untested slice coordinate, or None for empty slices.

    Parameters
    ----------
    lower, upper : FloatArray
        Current containing-box faces, with one value per coordinate.
    coordinate : int
        Zero-based slice coordinate.
    candidates : FloatArray
        Candidate face coordinates in search order.
    anchors, directions : FloatArray, BoolArray
        Aligned cut anchors and removal directions, with cuts on the first axis.
    maximum_points : int
        Positive grid-point cap for one slice test.

    Returns
    -------
    tuple of float and bool, or None
        The first slice with a member and ``True``, or the coordinate where its cap stops the
        proof and ``False``. None means every candidate slice is empty.
    """
    other = np.delete(np.arange(lower.size), coordinate)
    for value in candidates:
        active = np.where(
            directions[:, coordinate],
            value > anchors[:, coordinate],
            value < anchors[:, coordinate],
        )
        if not np.any(active):
            return float(value), True
        if other.size == 0:
            continue
        active_anchors = anchors[active][:, other]
        active_directions = directions[active][:, other]
        axes = []
        for column, dimension in enumerate(other):
            knots = active_anchors[~active_directions[:, column], column]
            axes.append(
                np.unique(
                    np.r_[
                        lower[dimension],
                        knots[(knots > lower[dimension]) & (knots <= upper[dimension])],
                    ]
                )
            )
        count = prod(axis.size for axis in axes)
        if count > maximum_points:
            return float(value), False
        shape = tuple(axis.size for axis in axes)
        for start in range(0, count, _PROOF_BATCH_SIZE):
            rows = np.arange(start, min(start + _PROOF_BATCH_SIZE, count))
            points = np.column_stack(
                [axis[item] for axis, item in zip(axes, np.unravel_index(rows, shape), strict=True)]
            )
            if not np.all(_corner_removed_rows(points, active_anchors, active_directions)):
                return float(value), True
    return None


def _detach_corner_cuts(
    cuts: Sequence[CornerCut],
    inside_samples: FloatArray,
    tolerance: float,
) -> tuple[CornerCut, ...]:
    """Align close, oppositely oriented anchor coordinates using inside spans.

    Parameters
    ----------
    cuts : sequence of CornerCut
        Cuts whose neighboring anchor coordinates may be aligned.
    inside_samples : FloatArray
        Inside evidence with one row per point and one column per coordinate.
    tolerance : float
        Nonnegative fraction of the inside span allowed for coordinate alignment.

    Returns
    -------
    tuple of CornerCut
        Replacement cuts. Zero tolerance or absent inside evidence leaves anchors unchanged.

    Notes
    -----
    Opposite orientation identifies candidate neighboring faces. Relative span allowances control
    which coordinates can collapse onto an earlier anchor. Positive tolerance can change geometry;
    this optional operation is separate from a redundancy proof.
    """

    if len(cuts) <= 1 or inside_samples.shape[0] == 0 or tolerance <= 0:
        return tuple(cuts)
    anchors = np.vstack([cut.anchor for cut in cuts]).copy()
    directions = np.vstack([cut.corner_direction for cut in cuts])
    allowed = tolerance * (np.max(inside_samples, axis=0) - np.min(inside_samples, axis=0))
    for index in range(len(cuts)):
        distance = anchors - anchors[index]
        distance[:, directions[index]] *= -1
        dimension = np.argmax(distance, axis=1)
        maximum = distance[np.arange(distance.shape[0]), dimension]
        should_collapse = np.abs(maximum) <= allowed[dimension]
        dimensions = (distance >= 0) & (distance <= allowed) & (directions != directions[index])
        for other in np.flatnonzero(should_collapse):
            anchors[other, dimensions[other]] = anchors[index, dimensions[other]]
    return tuple(
        CornerCut(anchor, direction) for anchor, direction in zip(anchors, directions, strict=True)
    )


@dataclass(frozen=True, slots=True, eq=False)
class CornerRemovalRegion(ImmutableArrayRecord):
    """Candidate region formed by removing open corner orthants from a design box.

    The region is the intersection of ``bounds`` and the envelope, without the orthant of every
    :class:`CornerCut` (see the module docstring for these terms). The region is read-only:
    updates, trimming, and growth return new regions. Text options follow the choice-name rule
    of :mod:`designoptpy.core.choices`. Construction does not check that the region is nonempty.

    Attributes
    ----------
    bounds : Box
        Read-only outer design bounds.
    cuts : tuple[CornerCut, ...], default=()
        Selected or accumulated corner cuts in component order.
    definition : RegionDefinition | None, default=None
        Retained evidence rows and their labels. ``None`` means that the region has no
        evidence, such as a pending or uninitialized region.
    measure_samples : int | None, default=None
        Positive Monte Carlo row count of :attr:`measure`. ``None`` uses
        ``measure_estimation_factor`` rows per evidence row.
    sampling_bounds : Box | None, default=None
        Explicit envelope inside ``bounds``. ``None`` uses the tight box of the in-domain inside
        evidence, or ``bounds`` without evidence. Updates of a region with an envelope, and
        growth, always store an explicit envelope.
    detach_tolerance : float, default=0.0
        Nonnegative finite fraction of the inside-evidence spans within which close, oppositely
        oriented anchor coordinates are aligned (see :func:`_detach_corner_cuts`). The spans
        come from the region that an update or growth starts from. Zero disables alignment.
        A positive value can change the geometry, so :attr:`exact_proposal_masks` is then
        false.
    shape_definition : str, default="extremes-and-anchors"
        Evidence rows marked as shape rows: ``extremes-and-anchors`` marks coordinate extrema
        and cut anchors, ``extremes`` only extrema, and ``none`` no row. Tradeoff: more shape
        rows can retain larger regions at higher run time. Membership does not depend on this
        choice, and another problem can favor another choice.
    normalize_growth_direction : bool, default=True
        If true, growth divides evidence displacements by the design-domain widths, for the
        evidence steps and for the ``proportional`` and ``isotropic`` comparisons. It does not
        change the ``corner-direction`` or ``diagonal`` anchor weights.
    growth_direction_type : str, default="proportional"
        Axis weights of anchor growth. ``proportional`` counts the limiting faces of the
        inside evidence. ``isotropic`` selects the axes with a negative directed inside
        displacement. ``corner-direction`` uses the physical distances from the anchor to the
        domain limits of its orthant. ``diagonal`` uses equal weights. See :meth:`expanded`.
    check_redundant_trimming_growth : bool, default=False
        If true, :meth:`expanded` applies the dominance check to the moved cuts. Growth runs no
        partition proof and does not use a cadence slot.
    check_redundant_trimming_update : bool, default=True
        If true, honor ``prune_redundant`` during :meth:`updated`; if false, append corner
        cuts without update-time redundancy pruning.
    check_duplicate_points_growth : bool, default=False
        If true, remove duplicate evidence rows after growth.
    check_duplicate_points_update : bool, default=True
        If true, remove duplicate evidence rows after an update.
    check_redundancy_cadence : int, default=10
        Positive number of cut-adding updates with pruning between partition-proof
        opportunities. Growth and evidence refreshes do not count. Tradeoff: a smaller cadence
        removes covered cuts sooner at the cost of more partition proofs. Between proofs the
        region can keep a covered cut. Such a cut excludes no point, but its anchor joins later
        evidence and growth moves it, so the cadence can change later iterations.
    redundancy_maximum_cells : int, default=100_000
        Positive cap on the representatives of one full partition proof. Above the cap, the
        local proofs of ``redundancy_neighbor_count`` run instead, and the full proof runs only
        when the remaining cuts fit the cap. An unproved cut stays.
    redundancy_neighbor_count : int, default=24
        Nonnegative maximum number of overlapping cuts in one local proof. Zero disables local
        proofs.
    sampling_box_maximum_points : int, default=100_000
        Positive grid-point cap of one slice test of the :attr:`sampling_box` search. A capped
        test keeps a larger containing box and never changes membership.
    perform_detailed_redundancy_check : bool, default=True
        If true, run the partition proof after the dominance check, at a cadence opportunity.
        Only an update that adds cuts runs it, because only new cuts can make kept cuts
        redundant.
    measure_estimation_factor : int, default=10
        Positive number of Monte Carlo rows per evidence row when ``measure_samples`` is
        ``None``.
    use_3d_operations : bool, default=False
        If true, membership classifies every row in one block. If false, a block holds at most
        ``2**21`` row-cut-coordinate entries, which bounds the temporary memory. Both give the
        same deficits.
    compute_variant_score : bool, default=False
        If false, the score of :meth:`classify` is the largest cut deficit. If true, it is the
        score of :func:`designoptpy.core.evaluation.deficit_to_label_score`. Both give the
        same membership. The variant score holds the full sample-by-cut deficit matrix in
        memory.
    redundancy_check_count : int, default=0
        Nonnegative number of counted updates since the partition-proof cadence restarted.
    trimming_options : CornerTrimmingOptions, default=CornerTrimmingOptions()
        Read-only removal-proposal settings of :meth:`propose_trimming`.
    measure_maximum_cells : int, default=100_000
        Nonnegative cap on the anchor-coordinate cells of the exact measure. Above the cap, or
        when the cell arithmetic is not representable, :attr:`measure` is the Monte Carlo
        estimate. Zero always selects the estimate. The cell count grows as the product of
        the anchor counts per axis. The exact value has no sampling error, so reported
        measures and growth inputs differ slightly from the estimate.

    Raises
    ------
    TypeError
        A field has an unsupported type, such as a text option that is not a string.
    ValueError
        A field value is outside its domain, a cut dimension differs from ``bounds``, or
        ``sampling_bounds`` does not lie inside ``bounds``.
    """

    bounds: Box
    cuts: tuple[CornerCut, ...] = ()
    definition: RegionDefinition | None = None
    measure_samples: int | None = None
    sampling_bounds: Box | None = None
    detach_tolerance: float = 0.0
    shape_definition: str = "extremes-and-anchors"
    normalize_growth_direction: bool = True
    growth_direction_type: str = "proportional"
    check_redundant_trimming_growth: bool = False
    check_redundant_trimming_update: bool = True
    check_duplicate_points_growth: bool = False
    check_duplicate_points_update: bool = True
    check_redundancy_cadence: int = 10
    redundancy_maximum_cells: int = 100_000
    redundancy_neighbor_count: int = 24
    sampling_box_maximum_points: int = 100_000
    perform_detailed_redundancy_check: bool = True
    measure_estimation_factor: int = 10
    use_3d_operations: bool = False
    compute_variant_score: bool = False
    redundancy_check_count: int = 0
    trimming_options: CornerTrimmingOptions = field(default_factory=CornerTrimmingOptions)
    measure_maximum_cells: int = 100_000

    _measure_cache: float | None = field(default=None, init=False, repr=False, compare=False)
    # Exact cell measure of the cuts, computed once: a one-entry tuple whose value is None when
    # the cells exceed their cap or their arithmetic is unavailable; None until computed.
    _exact_measure_cache: tuple[float | None] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _sampling_box_cache: Box | None = field(default=None, init=False, repr=False, compare=False)
    # Whether the face search of the cached sampling box completed every slice test.
    _sampling_box_complete: bool = field(default=False, init=False, repr=False, compare=False)
    # Orientation signs and oriented anchors of the cuts, filled at the first classification.
    _cut_matrix_cache: tuple[FloatArray, FloatArray] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    # Inside counts of the Monte Carlo estimates, keyed by sample count and seed.
    _estimate_cache: dict[tuple[int, int], int] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
        metadata={"immutable": "opaque"},
    )

    def __post_init__(self) -> None:
        """Validate the fields, normalize the flags and text options, and freeze the cut tuple."""
        _validate_region_fields(self.bounds, self.definition)
        if not isinstance(self.trimming_options, CornerTrimmingOptions):
            raise TypeError("trimming_options must be CornerTrimmingOptions")
        if not np.isfinite(self.detach_tolerance) or self.detach_tolerance < 0:
            raise ValueError("detach_tolerance must be finite and nonnegative")
        if self.measure_samples is not None:
            object.__setattr__(
                self,
                "measure_samples",
                validate_integer(self.measure_samples, "measure_samples", minimum=1),
            )
        for name in (
            "check_redundancy_cadence",
            "redundancy_maximum_cells",
            "sampling_box_maximum_points",
            "measure_estimation_factor",
        ):
            object.__setattr__(self, name, validate_integer(getattr(self, name), name, minimum=1))
        for name in ("redundancy_neighbor_count", "measure_maximum_cells"):
            object.__setattr__(self, name, validate_integer(getattr(self, name), name, minimum=0))
        if self.redundancy_check_count < 0:
            raise ValueError("redundancy_check_count must be nonnegative")
        for name in (
            "normalize_growth_direction",
            "check_redundant_trimming_growth",
            "check_redundant_trimming_update",
            "check_duplicate_points_growth",
            "check_duplicate_points_update",
            "perform_detailed_redundancy_check",
            "use_3d_operations",
            "compute_variant_score",
        ):
            object.__setattr__(self, name, _strict_logical(getattr(self, name), name))
        growth_type = parse_choice(
            self.growth_direction_type,
            ("proportional", "isotropic", "corner-direction", "diagonal"),
            name="growth_direction_type",
        )
        object.__setattr__(self, "growth_direction_type", growth_type)
        shape_definition = parse_choice(
            self.shape_definition,
            ("none", "extremes", "extremes-and-anchors"),
            name="shape_definition",
        )
        object.__setattr__(self, "shape_definition", shape_definition)
        if self.sampling_bounds is not None:
            _validate_contained_box(self.bounds, self.sampling_bounds, "sampling_bounds")
        if any(not isinstance(cut, CornerCut) for cut in self.cuts):
            raise TypeError("cuts must contain CornerCut records")
        if any(cut.anchor.size != self.bounds.dimension for cut in self.cuts):
            raise ValueError("corner cut dimensions differ from the region")
        object.__setattr__(self, "cuts", tuple(self.cuts))
        ImmutableArrayRecord.__post_init__(self)

    @property
    def sampling_box(self) -> Box:
        """Return the tight containing box of the region, the proposal box.

        A face search tests the candidate face coordinates of each axis with the partition
        knots (see :func:`_corner_sampling_box`). Samplers and Monte Carlo measure samples draw
        from this box. Membership and growth use :attr:`membership_box`, so tightening this
        box cannot change the region.

        Returns
        -------
        Box
            The smallest box of the region when the face search completes. A capped slice test
            (``sampling_box_maximum_points``) keeps a larger containing box. An empty region
            keeps its previous containing box, or the envelope when no previous box exists. A
            region without cuts returns its envelope.

        Raises
        ------
        ValueError
            The region has a definition but neither ``sampling_bounds`` nor an in-domain
            inside row, so it has no envelope.
        """
        if self._sampling_box_cache is None:
            box, complete = _corner_sampling_box(
                self.membership_box, self.cuts, self.sampling_box_maximum_points
            )
            object.__setattr__(self, "_sampling_box_cache", box)
            object.__setattr__(self, "_sampling_box_complete", complete)
        assert self._sampling_box_cache is not None
        return self._sampling_box_cache

    @property
    def membership_box(self) -> Box:
        """Return the envelope, outside which the default :meth:`classify` accepts no point.

        Returns
        -------
        Box
            ``sampling_bounds`` when set, else the tight inside-evidence box, or ``bounds``
            without evidence.

        Raises
        ------
        ValueError
            The region has a definition but no envelope (see :attr:`sampling_box`).
        """
        if self.sampling_bounds is not None:
            return self.sampling_bounds
        if self.definition is None:
            return self.bounds
        return _inside_evidence_box(self.definition, self.bounds)

    @property
    def plot_envelope(self) -> Box:
        """Return :attr:`membership_box`, the box that the candidate-space plotters cover.

        The envelope contains the region. An uninitialized region returns ``bounds``.

        Raises
        ------
        ValueError
            The region has a definition but no envelope (see :attr:`sampling_box`).
        """
        return self.membership_box

    @property
    def active_design(self) -> FloatArray:
        """Return the evidence rows labeled inside.

        Returns
        -------
        FloatArray
            Retained inside evidence with shape ``(n_active, dimension)``.
        """
        if self.definition is None:
            return np.empty((0, self.bounds.dimension), dtype=float)
        return self.definition.samples[self.definition.is_inside]

    @property
    def measure(self) -> float | None:
        """Return the region volume: exact when the cells fit their cap, otherwise an estimate.

        Returns
        -------
        float | None
            The exact envelope measure of a region without cuts, such as a pending region; zero
            for a flat box. For a region with cuts, the exact cell measure when
            ``measure_maximum_cells`` admits the cells, otherwise the estimate of
            :meth:`estimate_measure` with its default seed and ``measure_samples`` rows, or
            ``measure_estimation_factor`` rows per evidence row without an upper cap. ``None``
            for an uninitialized region.
        """
        if self._measure_cache is not None:
            return self._measure_cache
        if self.definition is None:
            if self.sampling_bounds is None:
                return None
            if not self.cuts:
                return self.sampling_bounds.measure
        result = self.estimate_measure(_measure_property_count(self))
        object.__setattr__(self, "_measure_cache", result.value)
        return result.value

    def estimate_measure(
        self,
        number_samples: int | None = None,
        *,
        seed: int = MEASURE_ESTIMATION_SEED,
        confidence_level: float = 0.95,
        refresh: bool = False,
        evaluation_batch_size: int | None = None,
    ) -> MeasureEstimate:
        """Return the exact cell measure, or a Monte Carlo estimate with its uncertainty.

        When ``measure_maximum_cells`` admits the anchor-coordinate cells, the method returns
        the exact measure and draws no sample. Otherwise it returns the Monte Carlo estimate of
        the :mod:`designoptpy.sso.regions.base` module docstring, which also explains the Wilson
        score intervals and the fixed seed. The region caches one estimate per sample count and
        seed, so another count or seed does not change :attr:`measure`.

        Parameters
        ----------
        number_samples : int or None, default=None
            Positive count without a cap: the caller chooses the work. ``None`` uses the count
            of :attr:`measure`.
        seed : int, default=MEASURE_ESTIMATION_SEED
            Seed of the local random number generator.
        confidence_level : float, default=0.95
            Coverage of the Wilson score intervals, strictly between zero and one.
        refresh : bool, default=False
            Whether to recompute a cached estimate of the same count and seed.
        evaluation_batch_size : int or None, default=None
            Positive cap on the rows drawn and classified per batch, which bounds temporary
            memory. ``None`` draws all rows in one batch. The estimate does not depend on it.

        Returns
        -------
        MeasureEstimate
            Measure, row counts, cache flag, seed, standard error, inside count, Wilson
            intervals of the inside fraction and of the measure, and the requested batch size.
            An uninitialized region returns ``None`` values and zero work. A region without
            cuts, or with cells under the cap, returns its exact measure without sampling: zero
            work, ``accepted_count=None``, and zero-width intervals.

        Raises
        ------
        TypeError
            ``number_samples``, ``seed``, or ``evaluation_batch_size`` is not an integer.
        ValueError
            ``number_samples`` or ``evaluation_batch_size`` is below one, ``confidence_level``
            is not strictly between zero and one, or the region has no envelope.

        Notes
        -----
        A sample with zero or only inside rows has standard error zero, although it does not
        certify an empty or a full proposal box; see
        :class:`~designoptpy.sso.regions.base.MeasureEstimate`. The batches continue one
        row-major generator stream, and the label of a row does not depend on its batch, so
        every batch size gives the same result, bit for bit.
        """
        exact = None
        if self.cuts and (self.definition is not None or self.sampling_bounds is not None):
            # The cell measure depends only on the read-only geometry, so it is computed once.
            # Component SSO measures a region several times per iteration.
            if self._exact_measure_cache is None:
                object.__setattr__(
                    self,
                    "_exact_measure_cache",
                    (
                        _exact_corner_measure(
                            self.membership_box, self.cuts, self.measure_maximum_cells
                        ),
                    ),
                )
            assert self._exact_measure_cache is not None
            exact = self._exact_measure_cache[0]
        return _estimate_measure(
            self,
            number_samples,
            seed,
            confidence_level,
            refresh,
            exact,
            evaluation_batch_size=evaluation_batch_size,
        )

    def classify(
        self,
        samples: ArrayLike,
        include_bounding_box: bool = True,
    ) -> RegionClassification:
        """Classify sample rows against the removed orthants and the selected box.

        The deficit of a row and a cut is the smallest directed coordinate difference from the
        anchor, so it is positive exactly when the cut removes the row. A row is inside when it
        lies in the selected box and no deficit is positive. :meth:`contains` returns the same
        labels without the scores.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.
        include_bounding_box : bool, default=True
            If true, the selected box is the envelope (:attr:`membership_box`). If false, it is
            ``bounds``, also for a pending region.

        Returns
        -------
        RegionClassification
            Membership mask and one ranking score per row. Nonpositive scores identify accepted
            rows. The cut score is combined with the selected box score through a maximum. With
            ``compute_variant_score=False``, the cut score is the largest deficit. With true,
            it is the score of :func:`designoptpy.core.evaluation.deficit_to_label_score`.
            These scores need not be distances to the region, especially with unequal units.

        Raises
        ------
        ValueError
            The samples are not a finite matrix with one column per coordinate, the region has
            a definition but no envelope, or a row lies so far outside the selected box that
            its box score is not finite.
        """
        points = _points(samples, self.bounds.dimension)
        include_bounding_box = _strict_logical(include_bounding_box, "include_bounding_box")
        bounding_box = self.membership_box if include_bounding_box else self.bounds
        if not self.cuts:
            return RegionClassification(*bounding_box.classify(points))
        if self.compute_variant_score:
            inside, score = deficit_to_label_score(self._cut_deficits(points, full=True))
        else:
            # A cut removes a row when every directed difference is positive, that is, when
            # their smallest value, the deficit, is positive.
            score = self._cut_deficits(points, full=False)
            inside = ~(score > 0)
        bounds_inside, bounds_score = bounding_box.classify(points)
        inside &= bounds_inside
        score = np.maximum(score, bounds_score)
        return RegionClassification(inside, score)

    def contains(self, samples: ArrayLike, include_bounding_box: bool = True) -> BoolArray:
        """Return the membership labels of :meth:`classify`, without the scores.

        Parameters
        ----------
        samples : array_like
            Finite values with samples on the first axis and one column per coordinate.
        include_bounding_box : bool, default=True
            Box selection of :meth:`classify`.

        Returns
        -------
        BoolArray, shape (n_samples,)
            True for a member row. The labels equal ``classify(samples,
            include_bounding_box).is_inside`` for every row.

        Raises
        ------
        ValueError
            The samples are not a finite matrix with one column per coordinate, or the region
            has a definition but no envelope (see :attr:`membership_box`).

        Notes
        -----
        The method computes no score and tests the cuts only on the rows inside the box, so it
        raises only the errors of the label arithmetic. :meth:`classify` raises an error when
        the box violation score of a row far outside the box is not finite; this method labels
        that row outside instead.
        """
        points = _points(samples, self.bounds.dimension)
        include_bounding_box = _strict_logical(include_bounding_box, "include_bounding_box")
        bounding_box = self.membership_box if include_bounding_box else self.bounds
        inside = bounding_box.contains(points)
        if self.cuts and np.any(inside):
            inside[inside] = ~(self._cut_deficits(points[inside], full=False) > 0)
        return inside

    def _cut_deficits(self, points: FloatArray, *, full: bool) -> FloatArray:
        """Return the cut deficits of validated rows: the full matrix, or each row maximum.

        Parameters
        ----------
        points : FloatArray, shape (n_samples, dimension)
            Finite rows in region coordinates. The region has at least one cut.
        full : bool
            True returns the sample-by-cut deficit matrix, which the variant score needs.
            False returns only the largest deficit of each row and keeps one block of rows.

        Returns
        -------
        FloatArray
            Shape ``(n_samples, n_cuts)`` when ``full``, else ``(n_samples,)``. A positive
            deficit means that the cut removes the row.

        Notes
        -----
        The directed difference is ``x - a`` where the orthant extends toward larger values and
        ``a - x`` elsewhere. With the orientation sign ``s`` of +1 or -1, it is
        ``s * x - s * a``. A sign flip is exact, and ``(-x) - (-a)`` rounds the same exact value
        as ``a - x``, also for the sign of zero, so both forms give the same bits. The loop keeps
        a running minimum over the coordinates, so it forms no rows-by-cuts-by-coordinates
        array. ``use_3d_operations`` sets the block size.
        """
        signs, oriented_anchors = self._cut_matrices()
        count, cuts = points.shape[0], oriented_anchors.shape[0]
        block_rows = (
            max(count, 1)
            if self.use_3d_operations
            else max(1, _CLASSIFY_BLOCK_ENTRIES // oriented_anchors.size)
        )
        block_rows = min(block_rows, max(count, 1))
        result = np.empty((count, cuts)) if full else np.empty(count)
        row_block = np.empty((block_rows, cuts))
        scratch = np.empty((block_rows, cuts))
        for start in range(0, count, block_rows):
            rows = points[start : start + block_rows]
            block = result[start : start + rows.shape[0]] if full else row_block[: rows.shape[0]]
            directed = scratch[: rows.shape[0]]
            for coordinate in range(oriented_anchors.shape[1]):
                target = block if coordinate == 0 else directed
                np.multiply(rows[:, coordinate, None], signs[None, :, coordinate], out=target)
                target -= oriented_anchors[None, :, coordinate]
                if coordinate > 0:
                    np.minimum(block, directed, out=block)
            if not full:
                result[start : start + rows.shape[0]] = np.max(block, axis=1)
        return result

    def _cut_matrices(self) -> tuple[FloatArray, FloatArray]:
        """Return the orientation signs and the oriented anchors of the cuts, computed once.

        Returns
        -------
        tuple of FloatArray
            Read-only matrices with shape ``(n_cuts, dimension)``: the sign +1 where an orthant
            extends toward larger values and -1 elsewhere, and each anchor times its signs.
        """
        if self._cut_matrix_cache is None:
            directions = np.stack([cut.corner_direction for cut in self.cuts])
            signs = np.where(directions, 1.0, -1.0)
            oriented = np.stack([cut.anchor for cut in self.cuts]) * signs
            signs.setflags(write=False)
            oriented.setflags(write=False)
            object.__setattr__(self, "_cut_matrix_cache", (signs, oriented))
        assert self._cut_matrix_cache is not None
        return self._cut_matrix_cache

    def generated(
        self,
        samples: ArrayLike,
        trimming_information: Sequence[CornerCut] | None = None,
        *,
        envelope: Box | None = None,
    ) -> CornerRemovalRegion:
        """Return a new region with these cuts, envelope, and evidence, and all other options.

        Prior cuts and evidence are discarded, and the redundancy-check cadence restarts. Every
        row is labeled by the default membership: the domain, the envelope, and the cuts.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.
        trimming_information : Sequence[CornerCut] | None, default=None
            Corner cuts for the new region. ``None`` applies no cuts.
        envelope : Box | None, default=None
            Explicit envelope inside ``bounds``, stored as ``sampling_bounds``. ``None`` derives
            the envelope from the tight box of the in-domain rows that no cut removes.

        Returns
        -------
        CornerRemovalRegion
            New region generated from the supplied samples and trimming cuts.

        Raises
        ------
        ValueError
            ``envelope`` is ``None`` and every row lies outside the domain or in a removed
            orthant. Negative evidence alone cannot define a region, so the domain is not used
            as a substitute envelope.
        """
        points = _points(samples, self.bounds.dimension)
        cuts = () if trimming_information is None else tuple(trimming_information)
        return _with_geometric_labels(
            self,
            points,
            cuts,
            envelope,
            0,
            shape_definition=self.shape_definition,
        )

    def update_candidate_space(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike | None = None,
        trimming_information: Sequence[CornerCut] | None = None,
    ) -> CornerRemovalRegion:
        """Return :meth:`updated` with these samples as new evidence and these cuts.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.
        is_inside : array_like or None, default=None
            Binary labels, one per sample. They are validated but not used: the cuts and the
            envelope determine the labels.
        trimming_information : Sequence[CornerCut] | None, default=None
            Additional corner cuts. ``None`` adds no cuts.

        Returns
        -------
        CornerRemovalRegion
            New read-only region containing the supplied corner cuts and evidence.
        """

        points = _points(samples, self.bounds.dimension)
        if is_inside is not None:
            _binary_labels(is_inside, points.shape[0])
        supplied = () if trimming_information is None else tuple(trimming_information)
        return self.updated(
            supplied,
            RegionDefinition(points, np.ones(points.shape[0], dtype=bool)),
        )

    def updated(
        self,
        cuts: Sequence[CornerCut],
        definition: RegionDefinition | None = None,
        *,
        prune_redundant: bool = True,
    ) -> CornerRemovalRegion:
        """Return a corner-removal region with new cuts and evidence.

        The result keeps the envelope of this region, so an update never enlarges the region,
        whatever new rows it receives. A pending region uses its box as the envelope. An
        uninitialized region is generated from the new evidence, as :meth:`generated` without
        ``envelope`` does.

        Parameters
        ----------
        cuts : Sequence[CornerCut]
            Additional corner cuts in input order.
        definition : RegionDefinition | None, default=None
            Evidence associated with the new cuts; ``None`` supplies no new points.
        prune_redundant : bool, default=True
            Whether to discard redundant corner cuts. ``check_redundant_trimming_update`` false
            overrides it.

        Returns
        -------
        CornerRemovalRegion
            Read-only region containing the retained cuts and merged evidence.

        Raises
        ------
        ValueError
            The region is uninitialized and every new row lies outside the domain or in a
            removed orthant, so no envelope exists (see :meth:`generated`).

        Notes
        -----
        Pruning runs only when the combined cuts number at least two. It always applies the
        dominance check. The partition proof runs only at a cadence opportunity of an update
        that adds cuts, with ``perform_detailed_redundancy_check`` true. An evidence refresh
        without cuts, such as the one that component trimming makes before ranking, therefore
        keeps every cut that the dominance check keeps. Pruning never changes membership; it
        changes only which anchors later growth moves and which anchors join the evidence.

        With a positive ``detach_tolerance`` and new cuts, anchor alignment runs after the
        pruning, with the inside-evidence spans of this region. Without inside evidence, such
        as for a pending region, no anchor moves.

        The merged evidence keeps only the coordinate extrema of the earlier evidence (see
        :func:`_extreme_evidence`), then adds the new samples and the anchors of the cuts that
        remain after pruning and alignment. The face search of the new sampling box starts
        from the sampling box of this region, or from the envelope with a positive
        ``detach_tolerance``, because alignment can change the geometry. An update without new
        cuts and with zero ``detach_tolerance`` keeps the membership, so it reuses a completely
        searched box.
        """
        combined = self.cuts + tuple(cuts)
        new_points = (
            np.empty((0, self.bounds.dimension), dtype=float)
            if definition is None
            else definition.samples
        )
        if self.definition is None and self.sampling_bounds is None:
            # An uninitialized region has no envelope; the new evidence defines it.
            return self.generated(new_points, combined)
        # A pending region is its envelope and has no earlier evidence rows.
        earlier = (
            np.empty((0, self.bounds.dimension), dtype=float)
            if self.definition is None
            else _extreme_evidence(self.definition)
        )
        check_count = self.redundancy_check_count
        # A single cut has no other cut to contain or cover it, so it is neither pruned nor
        # counted.
        should_prune = (
            prune_redundant and self.check_redundant_trimming_update and len(combined) > 1
        )
        if should_prune:
            combined = prune_corner_cuts(combined)
            if len(cuts) > 0:
                check_count += 1
                if check_count >= self.check_redundancy_cadence:
                    check_count = 0
                    if self.perform_detailed_redundancy_check:
                        combined = _detailed_corner_prune(
                            combined,
                            self.bounds,
                            maximum_cells=self.redundancy_maximum_cells,
                            neighbor_count=self.redundancy_neighbor_count,
                        )
        if self.detach_tolerance > 0 and len(cuts) > 0 and combined:
            # Alignment scales the inside-evidence spans of the region before the update.
            combined = _detach_corner_cuts(combined, self.active_design, self.detach_tolerance)
        # The evidence holds the final anchors of the retained cuts only.
        evidence = np.vstack((earlier, new_points, *(cut.anchor[None, :] for cut in combined)))
        if self.check_duplicate_points_update:
            evidence = np.unique(evidence, axis=0)
        result = _with_geometric_labels(
            self,
            evidence,
            combined,
            self.membership_box,
            check_count,
            shape_definition=self.shape_definition,
        )
        start = self.membership_box if self.detach_tolerance > 0 else self.sampling_box
        if len(cuts) == 0 and self.detach_tolerance == 0 and self._sampling_box_complete:
            # Without new cuts and anchor alignment the region keeps its membership: dominance
            # pruning removes only contained orthants, and the envelope stays. A search from a
            # complete box returns that box, so the search is not repeated.
            box, complete = start, True
        else:
            box, complete = _corner_sampling_box(start, combined, self.sampling_box_maximum_points)
        object.__setattr__(result, "_sampling_box_cache", box)
        object.__setattr__(result, "_sampling_box_complete", complete)
        return result

    def initialize_from_box(self, initial_box: Box) -> CornerRemovalRegion:
        """Return a pending region that is exactly ``initial_box``, with all other options.

        Until evidence arrives, membership is the box, the measure is the box measure (zero
        for a flat box), and growth moves the box faces.

        Parameters
        ----------
        initial_box : Box
            Initial envelope contained within ``bounds``.

        Returns
        -------
        CornerRemovalRegion
            Pending region without cuts and evidence, with a restarted check cadence.
        """
        _validate_contained_box(self.bounds, initial_box, "initial_box")
        return replace(
            self, cuts=(), definition=None, sampling_bounds=initial_box, redundancy_check_count=0
        )

    @property
    def exact_proposal_masks(self) -> bool:
        """Return whether applying a corner proposal removes exactly the members in its mask.

        True exactly when ``detach_tolerance`` is zero. A trial adds one removed orthant, the
        mask marks the rows inside it, and current members already lie outside the earlier
        orthants. A positive ``detach_tolerance`` moves the anchors of earlier cuts, which can
        change the membership of other rows.
        """
        return self.detach_tolerance == 0

    def propose_trimming(
        self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
    ) -> tuple[BoolArray, tuple[object, ...]]:
        """Propose corner cuts that remove one row, with ``trimming_options``.

        Parameters
        ----------
        samples : array_like
            All sample rows currently inside this component, in local coordinates.
        remove_index : int
            Zero-based rejected-row index within samples.
        is_keep : array_like
            Binary mask selecting retained data from the supplied rows.

        Returns
        -------
        tuple of numpy.ndarray and tuple
            Removal matrix and aligned cuts, as :func:`corner_removal_candidates` returns them.
        """
        # The option fields are the keyword settings of corner_removal_candidates.
        return corner_removal_candidates(
            samples, remove_index, is_keep, **asdict(self.trimming_options)
        )

    def apply_trimming(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike,
        information: Sequence[object],
        *,
        trial: bool = False,
    ) -> CornerRemovalRegion:
        """Return a new region with the selected proposed cuts added (see :meth:`updated`).

        Parameters
        ----------
        samples : array_like
            Local component rows used to refresh definition evidence.
        is_inside : array_like
            Binary labels after selected removals. They are validated but not used: the cuts
            and the envelope determine the labels, because finite row labels cannot define
            membership between samples.
        information : sequence of object
            :class:`CornerCut` records returned by :meth:`propose_trimming`.
        trial : bool, default=False
            Not used. Corner trials keep the partition proof, so the result does not depend on
            it.

        Returns
        -------
        CornerRemovalRegion
            Updated region with the same validated configuration.

        Raises
        ------
        TypeError
            An entry of ``information`` is not a :class:`CornerCut`.
        """
        if not all(isinstance(item, CornerCut) for item in information):
            raise TypeError("information must contain CornerCut payloads")
        cuts = tuple(item for item in information if isinstance(item, CornerCut))
        return self.update_candidate_space(samples, is_inside, cuts)

    def expanded(self, growth_rate: float) -> CornerRemovalRegion:
        """Move the envelope, corner anchors, and evidence outward within the design bounds.

        Parameters
        ----------
        growth_rate : float
            Nonnegative finite step in unit-domain coordinates, that is, as a fraction of the
            design-domain widths.

        Returns
        -------
        CornerRemovalRegion
            New read-only region expanded within its design bounds. A zero step returns this
            region.

        Raises
        ------
        ValueError
            ``growth_rate`` is negative or not finite.

        Notes
        -----
        Growth relaxes every part of the region:

        - The envelope grows by :func:`~designoptpy.core.geometry.grow_box`: each face moves
          outward by ``growth_rate`` times the domain width and is clipped to the domain, as a
          box region grows.
        - Each anchor moves toward its removed corner, which enlarges the retained region.
          ``growth_direction_type`` sets the axis weights, and the corner direction sets their
          signs. The step is the unit weight vector times ``growth_rate`` times the domain
          widths, clipped to the domain; a zero weight vector gives no step. No absolute floor
          applies to a width or a norm, because a floor would depend on the physical unit.
          ``proportional`` and ``isotropic`` give no weight without inside evidence, so the
          anchors then stay while the envelope grows.
        - Each evidence row in the domain gets two moved copies, one away from and one toward
          the inside centroid, or the domain center without inside evidence. Each step stops at
          the first domain face along its ray. Rows outside the domain are negative
          observations; they stay unchanged.

        A moved cut that removes no domain interior is discarded. With
        ``check_redundant_trimming_growth``, the dominance check then runs; growth runs no
        partition proof and uses no cadence slot. With a positive ``detach_tolerance``, anchor
        alignment follows.

        The grown evidence keeps the rows outside the domain, the in-domain coordinate extrema
        of the earlier evidence (see :func:`_extreme_evidence`), both moved copies of every
        in-domain row, and the anchors. Every row gets the label of the default membership of
        the grown region. A pending region grows only its envelope. A region with cuts and
        without evidence moves its cuts, because a grown region must relax its cuts; its
        anchors become its evidence. An uninitialized region is the whole domain and is
        returned unchanged, so its measure stays unavailable.
        """
        if not np.isfinite(growth_rate) or growth_rate < 0:
            raise ValueError("growth_rate must be nonnegative and finite")
        if growth_rate == 0 or (
            self.definition is None and self.sampling_bounds is None and not self.cuts
        ):
            # An uninitialized region is the whole domain, which cannot grow.
            return self
        grown_envelope = grow_box(self.membership_box, self.bounds, growth_rate)
        if self.definition is None and not self.cuts:
            # A pending box seed, also a point seed, grows its faces like a box region.
            return replace(self, sampling_bounds=grown_envelope)
        # The constructor requires a positive width for every domain coordinate.
        scale = (
            self.bounds.lengths
            if self.normalize_growth_direction
            else np.ones_like(self.bounds.lengths)
        )
        active = self.active_design
        inside = active / scale
        grown: list[CornerCut] = []
        for cut in self.cuts:
            if self.growth_direction_type == "diagonal":
                direction = np.ones(self.bounds.dimension)
            elif self.growth_direction_type == "corner-direction":
                direction = np.where(
                    cut.corner_direction,
                    self.bounds.upper - cut.anchor,
                    cut.anchor - self.bounds.lower,
                )
            elif inside.shape[0] == 0:
                # Without inside evidence no limiting face is known, so no axis gets weight
                # and the anchor stays.
                direction = np.zeros(self.bounds.dimension)
            else:
                distance = inside - cut.anchor / scale
                distance[:, cut.corner_direction] *= -1
                if self.growth_direction_type == "proportional":
                    direction = np.bincount(
                        np.argmax(distance, axis=1),
                        minlength=self.bounds.dimension,
                    ).astype(float)
                else:
                    direction = np.any(distance < 0, axis=0).astype(float)
            direction = np.where(cut.corner_direction, direction, -direction)
            unit = unit_directions(direction[None, :])[0]
            anchor = np.clip(
                cut.anchor + growth_rate * self.bounds.lengths * unit,
                self.bounds.lower,
                self.bounds.upper,
            )
            removes_interior = np.all(
                np.where(
                    cut.corner_direction,
                    anchor < self.bounds.upper,
                    anchor > self.bounds.lower,
                )
            )
            if removes_interior:
                grown.append(CornerCut(anchor, cut.corner_direction))
        anchors = tuple(grown)
        check_count = self.redundancy_check_count
        if self.check_redundant_trimming_growth and len(anchors) > 1:
            # Growth applies only the exact dominance check and uses no proof slot.
            anchors = prune_corner_cuts(anchors)
        if self.detach_tolerance > 0 and anchors:
            anchors = _detach_corner_cuts(anchors, active, self.detach_tolerance)
        center = (
            np.mean(active, axis=0)
            if active.shape[0]
            else (self.bounds.lower + self.bounds.upper) / 2
        )
        samples = (
            np.empty((0, self.bounds.dimension), dtype=float)
            if self.definition is None
            else self.definition.samples
        )
        if not samples.shape[0] and not anchors:
            # Every cut of a region without evidence now removes no domain interior.
            return replace(self, cuts=(), sampling_bounds=grown_envelope)
        # Only rows in the domain start a bounded domain ray; outside rows stay unchanged.
        contained = self.bounds.contains(samples)
        movable = samples[contained]
        # A physical step of growth_rate * widths * unit is a unit-domain step of growth_rate.
        unit = unit_directions((movable - center) / scale)
        start = self.bounds.unit_coordinates(movable)
        away = face_limited_steps(start, unit, growth_rate)
        toward = face_limited_steps(start, -unit, growth_rate)
        positive = self.bounds.interpolate(np.clip(start + away[:, None] * unit, 0.0, 1.0))
        negative = self.bounds.interpolate(np.clip(start - toward[:, None] * unit, 0.0, 1.0))
        extremes = (
            np.empty((0, self.bounds.dimension), dtype=float)
            if self.definition is None
            else _extreme_evidence(self.definition)
        )
        evidence = np.vstack(
            (
                samples[~contained],
                extremes[self.bounds.contains(extremes)],
                positive,
                negative,
                *(cut.anchor[None, :] for cut in anchors),
            )
        )
        if self.check_duplicate_points_growth:
            evidence = np.unique(evidence, axis=0)
        return _with_geometric_labels(
            self,
            evidence,
            anchors,
            grown_envelope,
            check_count,
            shape_definition=self.shape_definition,
        )


def all_corner_directions(dimension: int) -> tuple[BoolArray, ...]:
    """Return all Boolean corner orientations for a nonnegative dimension.

    Parameters
    ----------
    dimension : int
        Number of design coordinates. Each direction has one Boolean entry per coordinate.

    Returns
    -------
    tuple[BoolArray, ...]
        ``2**dimension`` Boolean vectors, each with shape ``(dimension,)``, in the order of
        :func:`itertools.product` over ``(False, True)``. See :class:`CornerCut` for their
        meaning.
    """

    return tuple(
        np.asarray(values, dtype=bool) for values in product((False, True), repeat=dimension)
    )


@lru_cache(maxsize=32)
def _corner_direction_table(dimension: int) -> BoolArray:
    """Return all corner orientations of one dimension as one read-only matrix.

    Parameters
    ----------
    dimension : int
        Positive number of design coordinates.

    Returns
    -------
    BoolArray, shape (2**dimension, dimension)
        The rows of :func:`all_corner_directions`, in the same order. The order decides ties
        between proposals in component trimming, so it must stay the order of
        :func:`itertools.product`. The matrix is read-only, because every caller shares it.
    """
    table = np.array(all_corner_directions(dimension), dtype=bool).reshape(-1, dimension)
    table.setflags(write=False)
    return table


def corner_cut_candidates(
    remove: ArrayLike,
    keep: ArrayLike,
    *,
    away_only: bool = True,
    slack: float = 0.5,
) -> tuple[CornerCut, ...]:
    """Construct corner cuts anchored between the rejected point and the kept centroid.

    The anchor is ``slack * remove + (1 - slack) * centroid``. The function does not rank the
    cuts.

    Parameters
    ----------
    remove : array_like
        One finite rejected vector with shape ``(dimension,)``.
    keep : array_like
        Finite retained reference matrix with shape ``(n_keep, dimension)``. Zero rows give
        no cut.
    away_only : bool, default=True
        If true, generate only the orthant directed away from the centroid: True on each axis
        where ``remove`` is at or above the centroid. If false, generate every direction.
    slack : float, default=0.5
        Anchor position in [0, 1] between the centroid (zero) and ``remove`` (one).

    Returns
    -------
    tuple[CornerCut, ...]
        Candidate removed orthants.

    Raises
    ------
    ValueError
        The dimensions differ, ``slack`` lies outside [0, 1], or the kept centroid or the anchor
        is outside the floating-point range.
    """

    rejected = as_float_array(remove, name="remove")
    retained = as_float_array(keep, name="keep")
    if rejected.ndim != 1 or retained.ndim != 2 or retained.shape[1] != rejected.size:
        raise ValueError("remove/keep dimensions differ")
    # Interpolation only: an extrapolated anchor can leave ``remove`` on the kept side.
    if not 0 <= slack <= 1:
        raise ValueError("slack must lie in [0, 1]")
    if retained.shape[0] == 0:
        return ()
    center = np.mean(retained, axis=0)
    anchor = rejected * slack + center * (1 - slack)
    directions: tuple[BoolArray, ...] = (
        (rejected >= center,) if away_only else all_corner_directions(rejected.size)
    )
    return tuple(CornerCut(anchor, direction) for direction in directions)


def corner_removal_candidates(
    samples: ArrayLike,
    remove_index: int,
    is_keep: ArrayLike,
    *,
    corners_to_test: str = "all",
    trimming_slack: float = 0.5,
    consider_only_keep_in_slack: bool = True,
    normalize_variables: bool = True,
    use_vectorized_operations: bool = False,
    maximum_candidates: int | None = None,
) -> tuple[BoolArray, tuple[CornerCut, ...]]:
    """Construct corner-removal masks and cuts from labeled samples.

    Each candidate orthant starts with its anchor at the target row and has one tested
    direction. On each axis, the anchor then moves away from the removed corner, which
    enlarges the orthant, up to the nearest allowed row whose limiting face is that axis and
    never beyond the sample bound. A
    proposal need not remove its target or keep every preferred row: inspect both in each
    mask column.

    Parameters
    ----------
    samples : array_like
        Values with samples on the first axis.
    remove_index : int
        Zero-based index of the target row proposed for removal.
    is_keep : array_like
        One Boolean entry per sample. True marks preferred keep evidence. With no true entry,
        no cut can be constructed and the result has zero proposals.
    corners_to_test, trimming_slack, consider_only_keep_in_slack, normalize_variables
        As in :class:`~designoptpy.sso.regions.trimming.CornerTrimmingOptions`, with the same
        defaults. The table below gives the candidate count of each ``corners_to_test`` mode.
    use_vectorized_operations, maximum_candidates
        As in :class:`~designoptpy.sso.regions.trimming.CornerTrimmingOptions`, with the same
        defaults.

    Returns
    -------
    tuple[BoolArray, tuple[CornerCut, ...]]
        Removal matrix with shape ``(n_samples, n_cuts)`` and aligned corner cuts. True marks
        a removed sample. An all-false ``is_keep`` gives zero columns.

    Raises
    ------
    GeometryUnavailableError
        The direction count exceeds ``maximum_candidates`` (status ``work-limit``). The
        message names the count and the cap. This error is not a
        :class:`TrimmingGeometryUnavailableError`, so a caller that catches only the
        arithmetic error does not hide a work limit.
    TrimmingGeometryUnavailableError
        A sample span, corner distance, or anchor is outside the floating-point range.
        Unavailable arithmetic never means an ordinary proposal that removes no rows.
    TypeError
        A setting has the wrong type: a switch is not Boolean, or ``maximum_candidates`` is
        neither ``None`` nor an integer.
    ValueError
        Samples or settings are invalid, or ``maximum_candidates`` is negative.

    Notes
    -----
    The largest scaled directed coordinate distance of a row from the anchor identifies its
    limiting face. For each axis, the function takes the nearest allowed row with that
    limiting face, capped by the sample bound of the axis, and moves the anchor by that
    distance times ``1 - trimming_slack``. Without an allowed row on an axis, the sample
    bound alone sets the distance. Slack one leaves the anchor at the target, which the open
    orthant retains, as it retains every boundary face.

    ======= ================================== =====================
    Mode    Orientations                       Candidate count
    ======= ================================== =====================
    all     Every Boolean direction            2**dimension
    away    One direction away from centroid   1
    ======= ================================== =====================

    ``all`` tests every direction for this anchor construction, not every possible corner
    placement. Its count grows exponentially with dimension. ``away`` saves distance work and
    memory but can miss a direction with a better retained region or less preferred-row loss.
    """

    points, keep = _proposal_inputs(samples, remove_index, is_keep)
    # The options record validates every keyword setting and normalizes the corner mode.
    options = CornerTrimmingOptions(
        corners_to_test,
        trimming_slack,
        consider_only_keep_in_slack,
        normalize_variables,
        use_vectorized_operations,
        maximum_candidates,
    )
    mode = options.corners_to_test
    if not np.any(keep):
        # Without a keep reference no cut can be constructed. Zero proposals state that fact;
        # they are not a proposal that removes no rows.
        return np.empty((points.shape[0], 0), dtype=bool), ()
    # The exact integer count needs no table, so the cap refuses an exponential enumeration
    # before any allocation. The message writes the count in power notation: Python refuses
    # the decimal text of an integer above 4300 digits, which 2**d passes near 14,300
    # coordinates, and that refusal would replace the work-limit error.
    count = 1 << points.shape[1] if mode == "all" else 1
    count_text = f"2**{points.shape[1]}" if mode == "all" else "1"
    _check_candidate_count(
        count, options.maximum_candidates, f"corner trimming needs {count_text} orientations"
    )
    remove = points[remove_index]
    if mode == "all":
        directions = _corner_direction_table(points.shape[1])
    else:
        directions = (remove >= np.mean(points[keep], axis=0))[None, :]
    sign = np.where(directions, -1.0, 1.0)
    lower = np.min(points, axis=0)
    upper = np.max(points, axis=0)
    with np.errstate(over="ignore"):
        scale = upper - lower if normalize_variables else np.ones(points.shape[1])
    if not np.all(np.isfinite(scale)):
        raise TrimmingGeometryUnavailableError(
            "corner trimming span is outside the floating-point range"
        )
    scale = np.where(scale != 0, scale, 1.0)

    def distances(
        current_anchors: FloatArray | None, *, limiting: bool
    ) -> tuple[FloatArray, np.ndarray | None]:
        """Return the largest scaled directed distance of every sample and cut.

        The directed distance of a sample on one coordinate is
        ``(sample - anchor) * sign / scale``. The largest one over the coordinates is negative
        exactly when the cut removes the sample. Its coordinate is the limiting face.

        Parameters
        ----------
        current_anchors : FloatArray or None
            Corner anchors with one anchor per row. ``None`` means that every anchor is the
            target row. The first pass then subtracts and scales each coordinate once for all
            corners, because only the signs differ between corners. A sign of +1 or -1 is exact
            and commutes with the rounded division, so the distances keep their bits.
        limiting : bool
            Whether to return the limiting coordinates.

        Returns
        -------
        tuple[FloatArray, np.ndarray | None]
            Sample-by-cut largest distances and, if ``limiting``, the first coordinate with
            that distance (as :func:`numpy.argmax` returns it); otherwise ``None``.
        """
        if use_vectorized_operations:
            anchor_rows = (
                np.broadcast_to(remove, directions.shape)
                if current_anchors is None
                else current_anchors
            )
            per_dimension = (
                (points[:, None, :] - anchor_rows[None, :, :])
                * sign[None, :, :]
                / scale[None, None, :]
            )
            return (
                np.max(per_dimension, axis=2),
                np.argmax(per_dimension, axis=2) if limiting else None,
            )
        # Running maximum over the coordinates of the sample-by-cut distances. A distance that
        # is strictly larger moves the limiting coordinate, so ties keep the first coordinate
        # as argmax does. numpy.maximum keeps the later operand of a tie, as the row maximum
        # of the other form does, so the stored maxima are the same bits.
        maximum = np.empty((points.shape[0], sign.shape[0]))
        first_limit = np.zeros(maximum.shape, dtype=np.intp) if limiting else None
        for coordinate in range(points.shape[1]):
            if current_anchors is None:
                distance = ((points[:, coordinate] - remove[coordinate]) / scale[coordinate])[
                    :, None
                ] * sign[None, :, coordinate]
            else:
                distance = (
                    (points[:, coordinate, None] - current_anchors[None, :, coordinate])
                    * sign[None, :, coordinate]
                    / scale[coordinate]
                )
            if coordinate == 0:
                maximum[...] = distance
                continue
            if first_limit is not None:
                first_limit[distance > maximum] = coordinate
            np.maximum(maximum, distance, out=maximum)
        return maximum, first_limit

    maximum_distance, limiting_dimension = distances(None, limiting=True)
    assert limiting_dimension is not None
    anchors = np.broadcast_to(remove, directions.shape).copy()
    if trimming_slack < 1:
        slack_to_bound = (upper - remove) * (sign > 0) + (remove - lower) * (sign < 0)
        allowed_sample = maximum_distance >= 0
        if consider_only_keep_in_slack:
            allowed_sample &= keep[:, None]
        allowed_slack = np.empty(directions.shape, dtype=float)
        for dimension in range(points.shape[1]):
            # For each corner, the nearest allowed evidence whose limiting face is this
            # coordinate. A corner without such evidence gets infinity.
            relevant = allowed_sample & (limiting_dimension == dimension)
            nearest = np.min(np.where(relevant, maximum_distance, np.inf), axis=0)
            # NumPy resolves a tie of -0.0 and 0.0 by the order of its reduction. This column
            # minimum and a minimum of the gathered rows of one corner visit the rows in other
            # orders, so a zero minimum is taken again from the gathered rows. A zero
            # displacement then keeps the sign of the per-corner search. The sign reaches an
            # anchor only when the target coordinate is -0.0.
            for column in np.flatnonzero(nearest == 0.0):
                nearest[column] = np.min(maximum_distance[relevant[:, column], column])
            available = nearest * scale[dimension]
            bound = slack_to_bound[:, dimension]
            # The sample bound caps the displacement. The bound wins only when it is smaller,
            # so a NaN bound (an overflowed span) leaves the evidence distance.
            allowed_slack[:, dimension] = np.where(bound < available, bound, available)
        allowed_slack = np.where(np.isfinite(allowed_slack), allowed_slack, 0.0)
        anchors = remove + (1 - trimming_slack) * allowed_slack * sign
        maximum_distance, _ = distances(anchors, limiting=False)
    if not (np.all(np.isfinite(maximum_distance)) and np.all(np.isfinite(anchors))):
        raise TrimmingGeometryUnavailableError(
            "corner trimming arithmetic is outside the floating-point range"
        )
    # The finite check above covers every anchor, and the directions are Boolean, so the cuts
    # skip the per-cut checks of the constructor.
    anchors = read_only_array(anchors, dtype=np.float64)
    directions = read_only_array(directions, dtype=bool)
    cuts = tuple(
        CornerCut._from_checked(anchor, direction)
        for anchor, direction in zip(anchors, directions, strict=True)
    )
    return np.asarray(maximum_distance < 0, dtype=bool), cuts
