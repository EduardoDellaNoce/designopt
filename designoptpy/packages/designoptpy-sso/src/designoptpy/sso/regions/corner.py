# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Represent candidate regions by removing oriented corners from a design box.

Corner anchors and direction flags identify the open regions to exclude. Cut boundaries remain
included.
Membership combines these exclusions with design bounds and configured evidence bounds.
Bounded redundancy proofs retain every cut whose coverage they cannot prove.
Trimming proposals construct candidate corner cuts and their removal masks from labeled samples.
Supported numeric domain: ordinary engineering magnitudes in double precision, with plain
formulas. The package README section "Supported numeric domain" lists the errors outside it.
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
    """Axis-aligned corner-removal anchor and orientation.

    The cut removes a point only when every directed coordinate inequality holds.
    True requires ``point[j] > anchor[j]``; false requires ``point[j] < anchor[j]``.
    Equality on any face remains retained. These strict inequalities define an
    open orthant, extending from the anchor in one direction on every axis.

    For anchor ``(2, 5)`` and direction ``(True, False)``, the cut removes points with
    ``x > 2`` and ``y < 5``. Points with ``x == 2`` or ``y == 5`` remain retained.

    Attributes
    ----------
    anchor : FloatArray
        Removed-corner anchor with shape ``(dimension,)``.
    corner_direction : BoolArray
        Boolean per-axis mask: true removes above the anchor; false removes
        below it. All coordinate inequalities must hold for removal.
    """

    anchor: FloatArray
    corner_direction: BoolArray

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data.

        No call-time inputs.

        The method reads ``anchor`` and ``corner_direction`` from the cut. The finite anchor
        is a nonempty vector. The Boolean direction has the same shape. Read-only copies
        retain one coordinate and one exclusion direction for each dimension.

        Returns
        -------
        None
            No return value.
        """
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

        Proposal generation builds all corner cuts of one target at once and checks their
        anchors together (see :func:`corner_removal_candidates`). This path skips the per-cut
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
        """Return the threshold after orienting every corner toward positive infinity.

        No call-time inputs.

        Returns
        -------
        FloatArray
            Anchor coordinates multiplied by the cut direction signs.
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

    The function tests the cuts of a group in chunks of several cuts in one comparison with
    three axes (rows, cuts, coordinates). :data:`_REMOVAL_BLOCK_ENTRIES` bounds that comparison,
    so a chunk of one cut is the rule for large row sets. Each chunk tests only the rows that no
    earlier chunk removed, and the oriented rows are compacted only after a chunk removes a row.
    A chunk does not skip the rows that one of its own cuts removes, so it can compare more pairs
    than one cut at a time; the block bound limits that extra work. Membership work grows with
    rows times cuts, and both grow during consolidation, so skipping removed rows saves the most
    where many rows lie in removed orthants, such as the grid of a face search.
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
    Corner membership changes only at a knot. Along each axis, the knots and the open
    intervals between them therefore partition the domain into product pieces of constant
    membership. Every grid point of these representatives lies in one piece, and every piece
    contains one grid point. Checking the grid is therefore an exact membership certificate.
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
    """Delete cuts sequentially only after a bounded rectilinear proof.

    Anchors partition each coordinate into open cells and singleton faces.
    Membership is constant on every resulting product stratum. One midpoint
    or endpoint per stratum is therefore an exact certificate for these open
    orthant cuts, including lower-dimensional and empty retained geometry.
    If the full partition exceeds its cap, a smaller neighbor proof runs first.
    Every deletion has a complete coverage proof; an unfinished proof keeps the cut.
    Finite evidence and projection choices do not establish redundancy.
    Rectilinear boundaries follow coordinate axes. A stratum is one cell interior, face, edge, or
    point.
    Membership stays constant within each such piece, so one representative suffices for that piece.

    Parameters
    ----------
    cuts : sequence of CornerCut
        Cuts considered for sequential removal.
    bounds : Box
        Domain in which redundancy must hold.
    maximum_cells : int
        Positive cap on the complete partition representative count.
    neighbor_count : int
        Maximum neighboring cuts in each local coverage proof. Zero disables local proofs.

    Returns
    -------
    tuple of CornerCut
        Cuts remaining after sequential proofs. Insufficient work retains unproved cuts.

    Notes
    -----
    Every representative lies in the bounds. A cut is redundant when each representative that
    it removes is also removed by another retained cut. The proof classifies every
    representative against every cut once, with the product-grid test of
    :func:`_corner_grid_removal`, and counts the retained cuts that remove each
    representative. The cuts are then tested in input order. A redundant cut leaves the
    retained set, so its removals leave the counts. This is the same sequential decision as
    testing each cut against the others separately. Memory holds one Boolean per
    representative and cut.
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
        Cuts retained after complete local coverage proofs.

    Notes
    -----
    The function ranks neighbors by their overlap fraction with the target corner. A sum
    below one cannot cover its volume, so that case needs no partition. Otherwise the
    function partitions the target corner at all selected anchors and tests every resulting
    face and interval. A covering subset
    proves coverage by the full union. A capped proof keeps the cut. Sequential deletions use
    only retained neighbors. The region stays unchanged, but later growth can change because
    it no longer moves a deleted anchor.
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
    """Candidate region formed by removing oriented corner orthants.

    Each :class:`CornerCut` anchor and Boolean direction identifies one open corner to remove.
    This corner is an orthant: it extends from the anchor in one selected direction on every axis.
    The retained region also intersects the design bounds and, by default, the envelope box:
    ``sampling_bounds`` when set, else the tight box of the in-domain inside evidence.
    ``measure`` is exact when the anchor-coordinate cells fit ``measure_maximum_cells``, and a
    repeatable Monte Carlo estimate otherwise. ``definition=None`` without cuts and with
    ``sampling_bounds`` is a pending region made by :meth:`initialize_from_box`: it is exactly
    that box, and its ``measure`` is the box measure. ``definition=None`` without
    ``sampling_bounds`` denotes an uninitialized region.

    Attributes
    ----------
    bounds : Box
        Read-only outer design bounds.
    cuts : tuple[CornerCut, ...]
        Selected or accumulated corner cuts in component order.
    definition : RegionDefinition | None
        Retained region data. ``None`` means the region has not been generated.
    measure_samples : int | None
        Monte Carlo row count; ``None`` uses the configured factor times evidence rows.
    measure_maximum_cells : int
        Nonnegative cap on the anchor-coordinate cells of the exact measure, default 100000.
        Above the cap, or when the cell arithmetic is not representable, the measure is the
        Monte Carlo estimate. Zero always selects the estimate. The exact value has no
        sampling error, so reported measures and the growth inputs shift slightly from
        the estimate. The cell count grows as the product of the anchor counts per axis.
    sampling_bounds : Box | None
        Explicit envelope inside ``bounds``. Membership and proposals use it. ``None`` uses the
        tight box of the in-domain inside evidence, or ``bounds`` without evidence. Updates
        of a region with an envelope, and growth, always store an explicit envelope.
    detach_tolerance : float
        Fraction of the inside-evidence spans allowed for aligning close, oppositely oriented
        anchors. The spans come from the region that an update or growth starts from.
        Positive values can change geometry; zero disables alignment.
    shape_definition : str
        ``extremes-and-anchors`` (default) marks coordinate extrema and cut anchors as shape
        rows. ``extremes`` marks only extrema; ``none`` marks no row. Letter case is ignored.
        More shape rows can retain larger regions at higher run time. Membership does not
        depend on these labels. A different problem can favor a different choice.
    normalize_growth_direction : bool
        If true, scale evidence displacements by design-domain widths for
        evidence growth and proportional/isotropic comparisons, default true.
        This flag does not change corner-direction or diagonal anchor weights.
    growth_direction_type : str
        ``proportional`` weights axes by limiting-face counts from inside evidence.
        ``isotropic`` selects axes with negative directed inside displacement.
        ``corner-direction`` uses physical distances to the removed corner's
        domain limits, independently of ``normalize_growth_direction``.
        ``diagonal`` uses equal weights, also independently of that flag.
        Every policy converts normalized signed weights to physical anchor
        movement by multiplying by the design-domain widths.
    check_redundant_trimming_growth : bool
        If true, remove dominated and duplicate same-direction corner cuts after moving their
        anchors during :meth:`expanded`. Growth runs no partition proof and does not use a
        cadence slot.
    check_redundant_trimming_update : bool
        If true, honor ``prune_redundant`` during :meth:`updated`; if false,
        append corner cuts without update-time redundancy pruning.
    check_duplicate_points_growth : bool
        If true, remove duplicate evidence rows after adding positively and
        negatively grown points and corner anchors.
    check_duplicate_points_update : bool
        If true, remove duplicate evidence rows after merging an update with
        prior samples and corner anchors.
    check_redundancy_cadence : int
        Number of cut-adding updates with pruning enabled between detailed-check opportunities,
        default 10. Growth and evidence-only refreshes do not use a cadence slot. The counter
        resets at each opportunity. A smaller cadence removes covered cuts sooner at
        the cost of more partition proofs. Between proofs the region can keep a cut that other
        cuts cover. Such a cut excludes no point. Its anchor still joins later evidence, and
        growth moves it with the other cuts. The cadence can therefore change later
        iterations.
    redundancy_maximum_cells : int
        Maximum number of partition representatives of the proof, default 100000. A larger
        partition skips the proof and keeps every cut.
    perform_detailed_redundancy_check : bool
        If true, run the exact partition proof after the cheap dominance check, at a cadence
        opportunity of an update that adds cuts.
        Only new cuts can make retained cuts redundant at an update, so an evidence refresh
        without cuts runs no proof. Growth runs no proof either, as for planar regions.
    measure_estimation_factor : int
        Multiplier used to derive the measure-estimation sample count.
    use_3d_operations : bool
        If true, membership classifies every row in one block. False, the default, classifies
        the rows in blocks of at most ``2**21`` row-cut-coordinate entries, which bounds the
        temporary memory. Both compute the same deficits: for each coordinate, they form the
        directed differences of the block rows and all cuts and keep their running minimum.
        The default score keeps only the largest deficit of each row; the variant score keeps
        the sample-by-cut deficit matrix.
    compute_variant_score : bool
        If false (the default), the score is the largest cut deficit. If true, the score is the
        negative geometric mean of inside margins or the Euclidean norm of positive
        outside violations. Both preserve membership; :meth:`classify` combines
        the cut score with the selected box score.
    redundancy_check_count : int
        Number of updates that added cuts since the detailed-check cadence restarted.
    redundancy_neighbor_count : int
        Maximum overlapping cuts for a local redundancy proof when the full partition exceeds
        ``redundancy_maximum_cells``. Default 24. Zero disables local proofs.
    sampling_box_maximum_points : int
        Positive grid-point cap for one sampling-box slice test, default 100000. A capped test
        keeps a larger containing box and never changes membership.
    trimming_options : CornerTrimmingOptions
        Read-only validated removal-proposal settings owned by this region.
        By default, proposals loop over the coordinates with sample-by-corner arrays, so no
        array has a coordinate axis, as the direct :func:`corner_removal_candidates` helper
        does. Sample-by-corner distances and masks remain allocated.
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
        """Validate constructor fields, normalize their values, and copy changeable data.

        No call-time inputs.

        The method reads the region bounds, evidence, corner cuts, growth settings, and work
        controls. Cuts must match the domain dimension. Tolerances are finite and nonnegative;
        configured work counts are positive, except a nonnegative redundancy-check count.
        The method normalizes Boolean flags, the growth mode, and the cut tuple. A sampling box must
        lie inside the domain. These checks preserve representation consistency without
        proving that the retained region has positive measure.

        Returns
        -------
        None
            No return value.
        """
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
        growth_type = self.growth_direction_type.casefold().replace("_", "-")
        if growth_type not in {"proportional", "isotropic", "corner-direction", "diagonal"}:
            raise ValueError(
                "growth_direction_type must be proportional, isotropic, "
                "corner-direction, or diagonal"
            )
        object.__setattr__(self, "growth_direction_type", growth_type)
        shape_definition = self.shape_definition.casefold()
        if shape_definition not in {"none", "extremes", "extremes-and-anchors"}:
            raise ValueError("shape_definition must be none, extremes, or extremes-and-anchors")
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
        """Return a tight containing box for the envelope minus the removed corners.

        No call-time inputs.

        Returns
        -------
        Box
            The smallest box of the region when the bounded face search completes. A capped
            slice test keeps a larger containing box. An empty region keeps its previous
            containing box, or the envelope when no previous box exists.
            A region without cuts returns its envelope directly.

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
        """Return the box outside which the default :meth:`classify` accepts no point.

        No call-time inputs.

        Returns
        -------
        Box
            The envelope: ``sampling_bounds`` when set, else the tight inside-evidence box,
            or ``bounds`` without evidence. Membership and growth use this envelope, so
            tightening :attr:`sampling_box` cannot change the represented region.
        """
        if self.sampling_bounds is not None:
            return self.sampling_bounds
        if self.definition is None:
            return self.bounds
        return _inside_evidence_box(self.definition, self.bounds)

    @property
    def plot_envelope(self) -> Box:
        """Return the box that the candidate-space plotters cover with their grid.

        No call-time inputs.

        Returns
        -------
        Box
            :attr:`membership_box`, the envelope. An uninitialized region, without definition
            and without ``sampling_bounds``, returns ``bounds``.

        Raises
        ------
        ValueError
            The region has a definition but no envelope (see :attr:`sampling_box`).

        Notes
        -----
        The default membership is the intersection of ``bounds`` and the envelope, without the
        removed corner orthants, so the envelope contains the region.
        """
        return self.membership_box

    @property
    def active_design(self) -> FloatArray:
        """Return retained definition points currently classified inside.

        No call-time inputs.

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

        No call-time inputs.

        Returns
        -------
        float | None
            The exact envelope measure of a region without cuts, such as a pending region
            (no definition, no cuts, and ``sampling_bounds`` set). It is zero for a flat box.
            The exact cell measure or the Monte Carlo estimate of :meth:`estimate_measure` for
            a region with cuts.
            ``None`` for an uninitialized region without ``sampling_bounds``.

        Notes
        -----
        A region without cuts classifies by its envelope box alone, so the box measure is its
        exact measure. A region with cuts is exact when ``measure_maximum_cells`` admits its
        anchor-coordinate cells (see :func:`_exact_corner_measure`).
        The Monte Carlo estimate uses a local generator seeded with
        :data:`MEASURE_ESTIMATION_SEED` rather than a caller-supplied one. Querying the
        property is therefore repeatable and free of side effects on any caller-supplied
        generator.
        The sample count is ``measure_samples`` when set. Otherwise it is
        ``measure_estimation_factor`` rows per evidence row, without an upper cap.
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

        Each read-only geometry owns its cache. Changing the requested sample
        count or seed refines independently without changing the scalar
        ``measure`` property's configured estimate. No caller random number generator (RNG) is
        consumed.

        When ``measure_maximum_cells`` admits the anchor-coordinate cells, the method returns
        the exact measure and draws no sample. Otherwise the method samples the proposal box
        uniformly and scales its volume by the fraction inside the region. This is Monte Carlo
        estimation. Reusing an estimate for the same count and seed is memoization.

        Parameters
        ----------
        number_samples : int or None
            Positive count. ``None`` uses ``measure_samples`` or the configured evidence-row factor.
            The count has no cap: the caller chooses the work.
        seed : int
            Seed of the local random number generator.
        confidence_level : float, default=0.95
            Coverage of the Wilson score intervals, strictly between zero and one.
        refresh : bool
            Whether to recompute an existing count-and-seed estimate.
        evaluation_batch_size : int or None, default=None
            Positive cap on the rows drawn and classified per batch, which bounds temporary
            memory. ``None`` draws all rows in one batch. The estimate does not depend on it.

        Returns
        -------
        MeasureEstimate
            Measure, row counts, cache flag, seed, standard error, inside count, Wilson
            intervals of the inside fraction and of the measure, and the requested batch size.
            Undefined geometry returns ``None`` values and zero work. A region without cuts, or
            with cells under the cap, returns its exact measure without sampling: zero work,
            ``accepted_count=None``, and zero-width intervals.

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
        certify an empty or a full proposal box. The Wilson interval keeps a positive width in
        these cases; see :class:`~designoptpy.sso.regions.base.MeasureEstimate`. Without cuts the
        region is exactly its envelope, so sampling would add only work.

        The batches continue one row-major generator stream, and the membership of a row does
        not depend on the other rows of its batch. Every batch size therefore gives the same
        estimate, counts, and intervals, bit for bit.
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
        """Classify points against removed corners and the optional envelope box.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.
        include_bounding_box : bool
            If true, the default membership, also restrict membership to the envelope
            (:attr:`membership_box`); if false, apply only outer bounds and cuts, also for a
            pending region.

        Returns
        -------
        RegionClassification
            Membership mask and one ranking score per row. Nonpositive scores
            identify accepted rows. The configured cut score is combined with
            the selected box score through a maximum.

        Notes
        -----
        A cut's deficit is the smallest directed coordinate difference from its
        anchor. Positive means every strict inequality holds and removes the row.
        With ``compute_variant_score=False``, the score is the largest cut deficit.
        With true, inside rows use the negative geometric mean of deficit
        margins. Outside rows use the Euclidean norm of positive deficits.
        See :func:`designoptpy.core.evaluation.deficit_to_label_score`.
        Both modes preserve the corner membership rule. The selected box also
        constrains membership and the final score. These aggregate scores need
        not be distances to the retained region, especially with unequal units.

        The selected box is the envelope, or ``bounds`` when ``include_bounding_box`` is
        false. A pending region has no cuts, so it is its envelope by default and the domain
        without the envelope.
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
        include_bounding_box : bool
            If true, the default membership, also restrict membership to the envelope
            (:attr:`membership_box`); if false, apply only outer bounds and cuts.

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
        The labels come from the same cut deficits as :meth:`classify` and from the inclusive
        box test of :meth:`~designoptpy.core.geometry.Box.contains`. The method computes no
        score: no variant score, no box violation score, and no score combination. It tests
        the cuts only on the rows inside the box. The label path therefore raises only the
        errors of the label arithmetic. :meth:`~designoptpy.core.geometry.Box.classify` raises
        an error when the normalized violation of a row far outside the box is not finite;
        this method labels that row outside instead.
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
        The deficit of a row and a cut is the smallest directed coordinate difference: ``x - a``
        where the orthant extends toward larger values and ``a - x`` where it extends toward
        smaller values. With the orientation sign ``s`` of +1 or -1, the difference is
        ``s * x - s * a``. A sign flip is exact, and ``(-x) - (-a)`` rounds the same exact value
        as ``a - x``, also for the sign of zero, so the deficits are the same bits as the
        difference form. The loop keeps a running minimum over the coordinates, so it forms no
        rows-by-cuts-by-coordinates array. One block holds every row with
        ``use_3d_operations``; otherwise a block holds at most ``2**21`` row-cut-coordinate
        entries, so the temporary memory stays bounded. Both give the same values.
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
        """Return the orientation signs and the oriented anchors of the cuts, cached.

        No call-time inputs.

        Returns
        -------
        tuple of FloatArray
            Read-only matrices with shape ``(n_cuts, dimension)``: the sign +1 where an orthant
            extends toward larger values and -1 elsewhere, and each anchor times its signs.

        Notes
        -----
        The region is immutable, so both matrices are constant for the object. Every new region,
        also from :func:`dataclasses.replace`, starts without them.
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
        """Replace corner cuts, envelope, and definition evidence in a new read-only region.

        Every row is labeled by the default membership: the domain, the envelope, and the
        cuts.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.
        trimming_information : Sequence[CornerCut] | None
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
        """Return a new read-only region with updated samples and cuts.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.
        is_inside : array_like or None
            Corner geometry determines labels from cuts; supplied labels do
            not replace geometric membership.
        trimming_information : Sequence[CornerCut] | None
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

        Parameters
        ----------
        cuts : Sequence[CornerCut]
            Additional corner cuts in input order.
        definition : RegionDefinition | None
            Evidence associated with the new cuts; ``None`` supplies no new points.
        prune_redundant : bool
            Whether to discard redundant corner cuts: dominated or duplicate cuts at every
            pruning event, and cuts that other cuts cover at a detailed-check opportunity.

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
        The returned envelope is the envelope of this region, so an update never enlarges the
        region, whatever new rows it receives. A pending region (initialized from a box, without
        evidence) follows the same rule with its box as the envelope. An uninitialized region,
        without ``sampling_bounds``, has no envelope: it is generated from the new evidence, as
        :meth:`generated` without ``envelope`` does.
        Pruning runs only when the combined cuts number at least two, as for planar regions.
        Cheap pruning (:func:`prune_corner_cuts`) removes same-direction cuts that
        another cut contains. Only an update that adds cuts counts one pruning event. Cadence and
        ``perform_detailed_redundancy_check`` control the detailed opportunity. That separate
        pass is the exact partition proof (:func:`_detailed_corner_prune`). It runs only for an
        update that adds cuts, because only new cuts can make retained cuts redundant at an
        update. An evidence refresh without cuts, such as the one that component trimming makes
        before ranking, therefore keeps every cut that the dominance check keeps. Pruning never
        changes membership at that moment; it changes only which anchors later growth moves and
        which anchors join the evidence.
        The merged evidence keeps only the coordinate extrema of the earlier evidence (see
        :func:`_extreme_evidence`). It then adds the new samples and the anchors of the cuts
        that remain after pruning and alignment.
        With a positive ``detach_tolerance`` and new cuts, anchor alignment uses the
        inside-evidence spans of this region, the region that the update starts from, as growth
        does. It runs after the redundancy pruning and before the single labeling pass.
        Without inside evidence, such as for a pending region, no anchor moves.
        The result receives its sampling box from a face search that starts from the sampling
        box of this region. An update without new cuts and with zero ``detach_tolerance`` keeps
        the membership, so it reuses that box when its face search completed every slice test;
        a new search would return the same box.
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
        """Initialize a separate pending region that is exactly a bounded local box.

        The region stores the box as its envelope ``sampling_bounds``, with no cuts and no
        evidence rows. Until evidence arrives, membership is the box, the measure is the box
        measure (zero for a flat box), and growth moves the box faces.

        Parameters
        ----------
        initial_box : Box
            Initial local envelope contained within the outer design domain.

        Returns
        -------
        CornerRemovalRegion
            Pending region with the envelope, retaining all object options.
        """
        _validate_contained_box(self.bounds, initial_box, "initial_box")
        return replace(
            self, cuts=(), definition=None, sampling_bounds=initial_box, redundancy_check_count=0
        )

    @property
    def exact_proposal_masks(self) -> bool:
        """Return whether applying a corner proposal removes exactly the rows of its mask.

        No call-time inputs.

        True when ``detach_tolerance`` is zero. A corner trial adds one removed orthant to the
        current cuts, and current members already lie outside the earlier orthants. The mask
        marks the rows inside the new orthant, and the proposals use only the samples and the
        trimming options, not the cuts. A positive ``detach_tolerance`` moves the anchors of
        earlier cuts, which can change the membership of other rows.

        Returns
        -------
        bool
            True exactly when detach_tolerance is zero. Only then does applying a
            proposal leave prior anchors unchanged, so its mask predicts all removed rows.
        """
        return self.detach_tolerance == 0

    def propose_trimming(
        self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
    ) -> tuple[BoolArray, tuple[object, ...]]:
        """Propose removals using this region's validated trimming options.

        By default, the proposals loop over the coordinates with sample-by-corner arrays, so
        no array has a coordinate axis. Sample-by-corner distances and masks remain allocated.
        The direct
        :func:`corner_removal_candidates` helper has the same default.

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
            Removal-mask columns and corresponding geometry description.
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
        """Apply selected object-owned proposals to a separate region.

        Parameters
        ----------
        samples : array_like
            Local component rows used to refresh definition evidence.
        is_inside : array_like
            Binary labels after selected removals. They are validated; combined cuts determine
            the returned geometric labels.
        information : sequence of object
            Geometry data returned by this region's previous proposal operation.
        trial : bool, default=False
            Accepted for the :class:`TrimmableCandidateRegion` contract. Corner trials keep
            the detailed redundancy check, so the result does not depend on it.

        Returns
        -------
        CornerRemovalRegion
            Updated region with the same validated configuration.

        Notes
        -----
        Each selected open orthant is added to the existing cuts. Membership is recomputed from
        geometry, because finite row labels cannot define membership between samples.
        """
        if not all(isinstance(item, CornerCut) for item in information):
            raise TypeError("information must contain CornerCut payloads")
        cuts = tuple(item for item in information if isinstance(item, CornerCut))
        return self.update_candidate_space(samples, is_inside, cuts)

    def expanded(self, growth_rate: float) -> CornerRemovalRegion:
        """Move the envelope, corner anchors, and definition evidence outward within bounds.

        Parameters
        ----------
        growth_rate : float
            Nonnegative step multiplied by outer-domain widths after direction normalization.

        Returns
        -------
        CornerRemovalRegion
            New read-only region expanded within its design bounds.

        Raises
        ------
        ValueError
            ``growth_rate`` is negative or not finite.

        Notes
        -----
        The envelope grows by :func:`~designoptpy.core.geometry.grow_box`: each face moves outward
        by ``growth_rate`` times the domain width and is clipped to the domain, as a box region
        grows. A pending region without evidence and cuts grows only its envelope. A region
        with cuts and without evidence moves its cuts, because a grown region must relax its
        cuts. Its anchors become its evidence. An uninitialized region, without evidence, cuts,
        and ``sampling_bounds``, is the whole domain and is returned unchanged, so its measure
        stays unavailable.
        Moving an anchor toward its removed corner enlarges the retained region.
        The selected policy sets axis weights; corner signs orient movement.
        Proportional and isotropic policies compare inside evidence with each anchor.
        Without inside evidence they give no axis weight, so the anchors stay while the
        envelope grows. ``normalize_growth_direction`` scales those comparisons and
        evidence-to-centroid directions. Proportional weights count limiting
        faces; isotropic weights use signs of directed evidence displacements.
        Corner-direction instead uses physical distances to domain faces.
        Diagonal uses equal weights. Neither anchor policy uses that flag.
        Every anchor step turns its weight vector into a unit vector, then multiplies each
        coordinate by the domain width and ``growth_rate``. A zero weight vector stays zero. No
        absolute floor applies to a width or a norm, because such a floor would depend on the
        physical unit. Anchors are clipped to the domain.
        A moved cut that can no longer remove domain interior is discarded. With
        ``check_redundant_trimming_growth`` and at least two moved cuts, the exact dominance
        check of :func:`prune_corner_cuts` then runs without using a cadence slot.
        Growth runs no partition proof, as planar growth runs no
        linear-program check.
        Evidence steps also use domain widths after direction normalization. This expresses
        step size as a fraction of the corresponding variable's range.
        Each evidence row in the domain moves away from and toward the inside centroid, or the
        domain center without inside evidence. Each of the two steps stops at the first domain
        face along its ray, so a moved copy stays on the ray of its row. Rows outside the domain
        are negative observations; they stay unchanged and are not moved into the domain.
        The grown evidence keeps the rows outside the domain, the in-domain coordinate extrema
        of the earlier evidence (see :func:`_extreme_evidence`), both moved copies of every
        in-domain row, and the anchors. Every row gets the label of the default membership of
        the grown region.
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
        ``2**dimension`` Boolean vectors, each with shape ``(dimension,)``.
        Under :class:`CornerCut`, true removes strictly above its anchor and
        false removes strictly below it. Removal requires every coordinate
        inequality; equality remains retained.

    Notes
    -----
    Each coordinate has two possible orientations. Their Cartesian product
    therefore contains ``2**dimension`` open orthants.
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
    """Construct open corner cuts anchored between the rejected point and kept centroid.

    An orthant extends from its anchor in one selected direction on every coordinate axis.

    Parameters
    ----------
    remove : array_like
        One finite rejected vector with shape ``(dimension,)``.
    keep : array_like
        Finite retained reference matrix with shape ``(n_keep, dimension)``.
    away_only : bool
        If true, generate only the corner directed away from the retained-row
        centroid; otherwise enumerate every orthant direction.
    slack : float
        Interpolation fraction between rejected and retained boundary evidence.

    Returns
    -------
    tuple[CornerCut, ...]
        Candidate removed orthants. Costs are assigned independently by the
        configured cut-ranking strategy.

    Raises
    ------
    ValueError
        The kept centroid or the interpolated anchor is outside the floating-point range.

    Notes
    -----
    The anchor is ``slack * remove + (1 - slack) * centroid``.
    Direction flags select the removed open orthant. Its boundary remains included.
    """

    rejected = as_float_array(remove, name="remove")
    retained = as_float_array(keep, name="keep")
    if rejected.ndim != 1 or retained.ndim != 2 or retained.shape[1] != rejected.size:
        raise ValueError("remove/keep dimensions differ")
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

    An orthant extends from its anchor in one selected direction on every coordinate axis.
    Vectorized operations calculate many candidate distances together as arrays.

    Parameters
    ----------
    samples : array_like
        Values with samples on the first axis.
    remove_index : int
        Zero-based index of the target row proposed for removal. Removal is
        not guaranteed; inspect its entries in the returned mask.
    is_keep : array_like
        One Boolean entry per sample. True identifies preferred keep evidence,
        not a guarantee of survival under every proposed cut. With no true entry,
        no cut can be constructed and the result has zero proposals.
    corners_to_test : str
        ``all`` tests ``2**dimension`` orientations, the default. ``away`` tests
        one orientation away from the kept centroid, the coordinate-wise mean.
        See the table below for the search and work tradeoff.
    trimming_slack : float
        Fraction in [0, 1], default 0.5. Zero uses the full allowed displacement
        on each limiting face, capped by sample bounds; 0.5 uses half. One
        leaves the anchor at the target. This is not centroid interpolation.
    consider_only_keep_in_slack : bool
        If true, only preferred keep rows limit corner displacement, default
        true. Otherwise every row outside the open corner may limit it. The
        target itself can then block displacement on a face and remain retained.
    normalize_variables : bool
        If true, divide corner distances by each variable's full sample span
        when determining limiting dimensions and slack, default true. Equal
        fractions of nonzero ranges receive equal weight. This can change
        limiting faces and retained geometry. A zero span uses working scale one.
    use_vectorized_operations : bool, default=False
        If True, use arrays with axes (samples, corners, coordinates). Coordinate workspace
        grows as their product. If False, loop over the coordinates and keep a running
        maximum of the sample-by-corner distances, with workspace samples times corners. Both
        give the same masks and cuts and retain sample-by-corner distances and masks. The
        default matches :class:`CornerTrimmingOptions`.
    maximum_candidates : int | None
        Optional nonnegative cap on the orientation count, default ``None`` (no cap). The
        count is the "Candidate count" column of the table below. The check runs after the
        input checks and after the zero-proposal return of an all-false ``is_keep``, before
        the orientation table is built. The count is an exact Python integer, so a large
        dimension cannot overflow it.

    Returns
    -------
    tuple[BoolArray, tuple[CornerCut, ...]]
        Removal matrix with shape ``(n_samples, n_cuts)`` and aligned corner cuts.
        True marks a removed sample. Inspect target removal and preferred-row
        loss for each column; neither outcome is guaranteed by the input labels.
        An all-false ``is_keep`` gives zero columns.

    Raises
    ------
    GeometryUnavailableError
        The orientation count exceeds ``maximum_candidates`` (status ``work-limit``). The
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
    Each sample's largest signed coordinate distance identifies its limiting
    face. For each axis, the function chooses the nearest allowed evidence on that limiting
    face, capped by the corresponding full-sample bound. The anchor moves by
    that displacement times ``1 - trimming_slack``. Thus zero uses the full
    allowance and 0.5 uses half; neither means centroid interpolation.
    Slack one leaves the target at the anchor. Strict corner inequalities retain
    that target and every boundary face. Other allowed evidence can also prevent
    target removal. Preferred keep labels guide placement without certifying
    that every preferred row survives.

    ======= ================================== =====================
    Mode    Orientations                       Candidate count
    ======= ================================== =====================
    all     Every Boolean direction            2**dimension
    away    One direction away from centroid   1
    ======= ================================== =====================

    All exhausts orientations for this anchor construction, not every possible
    corner placement. Its count grows exponentially with dimension. Away saves
    distance work and memory but can miss an orientation with a better retained
    region or less preferred-row loss. ``maximum_candidates`` refuses an exhaustive search
    above its cap before allocation; a cap of 1024 permits it through ten coordinates.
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
