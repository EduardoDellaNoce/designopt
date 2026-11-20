# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Represent candidate regions with a design box and planar cuts.

Membership requires each point to satisfy every retained half-space and the applicable bounds.
Cut normals define the retained side of each plane. Growth moves the boundaries within the outer
design domain.
Redundancy checks remove cuts under the configured rule: by default only with an exact proof,
or, with the opt-in witness rule, without proof when no projected evidence row is a witness.
Trimming proposals construct candidate planes and their removal masks from labeled samples.
Planar, bounding-box, and convex-hull regions use these proposals.
Supported numeric domain: ordinary engineering magnitudes in double precision, with plain
formulas. The package README section "Supported numeric domain" lists the errors outside it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import chain, combinations, islice
from math import comb
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_vector,
    read_only_array,
)
from designoptpy.core.evaluation import DeficitScoringPolicy
from designoptpy.core.geometry import Box, grow_box
from designoptpy.core.validation import validate_integer

from ..geometry_policy import GeometryUnavailableError
from ._planar_geometry import (
    cuts_restrict_box,
    face_limited_steps,
    normalized_halfspaces,
    planar_deficits,
    planar_rounding_factor,
    stacked_planar_deficits,
    unit_directions,
)
from .base import (
    MEASURE_ESTIMATION_SEED,
    MeasureEstimate,
    RegionClassification,
    RegionDefinition,
    TrimmingGeometryUnavailableError,
    _binary_labels,
    _binary_logical,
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
from .trimming import PlanarTrimmingOptions, _check_candidate_count, _proposal_inputs

#: Cut count of the first chunk of :meth:`PlanarRegion.contains`; each later chunk doubles it.
#: A chunk of cuts tests only the rows that the earlier chunks kept. The chunk sizes set only
#: the work, not a label.
_FIRST_LABEL_CHUNK_CUTS = 32
#: Smallest row-cut pair count of one chunk of :meth:`PlanarRegion.contains`, so a query with
#: few rows tests many cuts in one chunk.
_LABEL_CHUNK_PAIRS = 2**13


@dataclass(frozen=True, slots=True, eq=False)
class PlanarHullEvidence(ImmutableArrayRecord):
    """Store reconstructed geometry or an explicit reason it is unavailable.

    Attributes
    ----------
    vertices, simplices : numpy.ndarray | None
        Free-coordinate vertices and facet indices. ``None`` means unavailable.
        Empty arrays describe a completed reconstruction of an empty region.
    measure : float | None
        Measure in the returned free-coordinate space, or ``None`` when
        unavailable. A nonempty lower-dimensional slice has zero measure.
        A feasible fully fixed point has measure one by the zero-dimensional
        convention; an infeasible point has zero.
    complete : bool
        Whether reconstruction completed within the work and arithmetic limits.
    status : str
        ``complete``, ``undefined``, ``work-limit``, or ``arithmetic-unavailable``.
    """

    vertices: FloatArray | None
    simplices: IntArray | None
    measure: float | None
    complete: bool
    status: str


@dataclass(frozen=True, slots=True, eq=False)
class PlanarCut(ImmutableArrayRecord):
    """One normalized inward-facing half-space cut.

    A point is inside when ``point @ direction >= threshold``, where
    ``direction = inward_normal / normalization``.  All vectors have shape
    ``(dimension,)``.
    A half-space includes a plane and all points on one side. Its normal is perpendicular to that
    plane.

    Attributes
    ----------
    anchor : FloatArray
        Point on the cutting plane with shape ``(dimension,)``.
    inward_normal : FloatArray
        Finite, nonzero numerator of the scaled cut direction.
    normalization : FloatArray
        Finite positive per-dimension scale factors used when evaluating signed distances.
        A negative scale would silently reverse the kept side of the plane, and a zero scale
        has no direction, so both raise an error.

    Raises
    ------
    ValueError
        The arrays differ in shape, ``inward_normal`` is zero, a ``normalization`` entry is not
        positive, or the ratio ``inward_normal / normalization`` is not finite or is zero in
        every entry. The supported domain is ordinary engineering magnitudes in double precision.
    """

    anchor: FloatArray
    inward_normal: FloatArray
    normalization: FloatArray
    # The checked quotient inward_normal / normalization. Construction computes it once, so
    # each half-space test reads it instead of dividing again. Equality ignores it, because
    # the three fields above determine it.
    _direction: FloatArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data.

        No call-time inputs.

        The method reads ``anchor``, ``inward_normal``, and ``normalization`` from the cut.
        All are equal-width nonempty finite vectors, the normal is nonzero, and every
        normalization entry is positive. The scaled normal must remain finite and nonzero, so
        the half-space direction remains representable in double precision. The method keeps
        this checked quotient as the read-only :attr:`direction`.

        Returns
        -------
        None
            No return value.
        """
        anchor = as_vector(self.anchor, name="anchor")
        normal = as_vector(self.inward_normal, name="inward_normal")
        normalization = as_vector(self.normalization, name="normalization")
        if not anchor.size or normal.shape != anchor.shape or normalization.shape != anchor.shape:
            raise ValueError("planar cut arrays must be equal one-dimensional vectors")
        if not np.any(normal != 0.0):
            raise ValueError("inward_normal must be nonzero")
        if np.any(normalization <= 0):
            raise ValueError("normalization entries must be positive")
        with np.errstate(over="ignore", under="ignore"):
            direction = normal / normalization
        if not np.all(np.isfinite(direction)) or not np.any(direction != 0.0):
            raise ValueError(
                "planar cut direction inward_normal / normalization is outside the "
                "floating-point range"
            )
        object.__setattr__(self, "anchor", anchor)
        object.__setattr__(self, "inward_normal", normal)
        object.__setattr__(self, "normalization", normalization)
        object.__setattr__(self, "_direction", direction)
        ImmutableArrayRecord.__post_init__(self)

    @classmethod
    def _from_checked(
        cls,
        anchor: FloatArray,
        inward_normal: FloatArray,
        normalization: FloatArray,
        direction: FloatArray,
    ) -> PlanarCut:
        """Return a cut from read-only vectors that already passed the checks of the constructor.

        Proposal generation and growth build many cuts at once and check them together (see
        :func:`planar_trimming_candidates` and :meth:`PlanarRegion.expanded`). This path skips
        the per-cut checks and copies; each field holds the numbers that the constructor would
        store.

        Parameters
        ----------
        anchor, inward_normal : FloatArray
            Read-only finite vectors of equal length; the normal is nonzero.
        normalization : FloatArray
            Read-only finite vector of positive entries, such that
            ``inward_normal / normalization`` is finite and nonzero.
        direction : FloatArray
            Read-only vector equal, bit for bit, to ``inward_normal / normalization``.

        Returns
        -------
        PlanarCut
            Cut that stores the supplied vectors without copying them.
        """
        cut = object.__new__(cls)
        object.__setattr__(cut, "anchor", anchor)
        object.__setattr__(cut, "inward_normal", inward_normal)
        object.__setattr__(cut, "normalization", normalization)
        object.__setattr__(cut, "_direction", direction)
        return cut

    @property
    def direction(self) -> FloatArray:
        """Return the scaled inward direction used by the half-space test.

        No call-time inputs.

        Returns
        -------
        FloatArray
            Finite, nonzero ``inward_normal / normalization`` pointing toward the
            retained half-space. Construction checks this ratio and computes it once, so
            every call returns the same read-only array.
        """

        return self._direction

    @property
    def threshold(self) -> float:
        """Return the threshold in ``point @ direction >= threshold`` form.

        No call-time inputs.

        Returns
        -------
        float
            Signed threshold used by the planar-cut half-space test.
        """

        return float(self.anchor @ self.direction)


def prune_planar_cuts(
    cuts: Sequence[PlanarCut],
    bounds: Box,
    *,
    redundancy_margin: float = 1e-6,
    detailed: bool = True,
    witnesses: Sequence[FloatArray | None] | None = None,
    redundancy_proof: Literal["screened", "per-cut"] = "screened",
) -> tuple[tuple[PlanarCut, ...], tuple[FloatArray | None, ...]]:
    """Remove duplicate, dominated, and geometrically redundant half-spaces.

    First, half-spaces with exactly equal unit normals are compared directly: of such a
    group, only the strictest one, with the largest threshold, stays, in its own input position.
    This is the only cheap rule. A cut that retains the whole domain or excludes the whole
    domain gets no special treatment. When ``detailed`` is true,
    each remaining half-space must then show that it is needed. This needs some point of the
    bounds that satisfies every other remaining half-space and has a projection below this
    one's threshold plus ``redundancy_margin``. A point with this property is a
    non-redundancy witness. A
    supplied witness that still has the property keeps its cut directly. Otherwise a bounded
    linear program searches for a witness. If no witness exists, the half-space is redundant by
    at least the margin and is removed.

    Parameters
    ----------
    cuts : sequence of PlanarCut
        Candidate half-spaces in a common dimension.
    bounds : Box
        Bounded domain used by the redundancy linear programs.
    redundancy_margin : float, default=1e-6
        Nonnegative finite margin in unit-box projection coordinates, that is, in fractions of
        the domain widths along the unit normal. A cut is removed only when the other cuts
        imply its inequality with at least this margin. A larger margin keeps more cuts.
    detailed : bool, default=True
        Enable bounded geometric redundancy checks after the equal-normal pass.
    witnesses : sequence of FloatArray or None, optional
        One entry per cut: a design point with shape ``(dimension,)`` from an earlier
        detailed check, or None. Each supplied point is checked again before use, so an
        invalid point costs one linear program but cannot keep a redundant cut.
        None, the default, supplies no witnesses.
    redundancy_proof : {"screened", "per-cut"}, default="screened"
        How the detailed check reaches its linear-program decisions. ``"per-cut"`` solves one
        linear program for each cut without a witness, in input order. ``"screened"`` decides
        most cuts with block-diagonal programs and weak-duality bounds and solves only the
        remaining tests one by one (see :func:`_screened_proof`). Both give the same cuts
        unless a solver misses a minimum by more than ``redundancy_margin`` or fails on a
        test that a proven bound decides; ``"screened"`` needs far fewer solver calls when
        many cuts lack a witness.

    Returns
    -------
    cuts : tuple of PlanarCut
        Nondominated cuts, each in its input order.
    witnesses : tuple of FloatArray or None
        One entry per returned cut. After a detailed check, an array is a design point. It
        satisfies every other returned cut. Its projection on its own unit normal is
        below its threshold plus ``redundancy_margin``. None means that no witness is known:
        the check failed or had no other cut to compare. Without a detailed check, the
        supplied entries are returned unchecked.

    Raises
    ------
    ValueError
        ``redundancy_margin`` is negative or not finite, ``witnesses`` does not have one
        entry per cut, or ``redundancy_proof`` is unknown.
    GeometryUnavailableError
        A unit-box coefficient or threshold is outside the floating-point range.

    Notes
    -----
    Unit-box projection separates physical units from the comparison thresholds. Each cut
    ``x @ w >= a @ w`` becomes ``m @ u >= t`` with ``u = (x - lower) / widths`` and
    ``m = widths * w``. Division by ``|m|`` gives its unit normal and threshold. The unit normal
    comes from ``m`` alone, so cuts with equal coefficients, such as one cut moved to other
    anchors, get bitwise-equal unit normals. Only that exact equality groups cuts without a
    linear program: two cuts with equal normals keep the set of the stricter one exactly.
    Nearly parallel cuts are not grouped, because a narrow strip between them can be a
    necessary part of the region.

    A cut that retains the whole domain excludes no point, so keeping it does not change the
    region. The detailed check or the next growth removes it. A cut that excludes the whole
    domain already gives the empty set together with any other cuts. Neither case needs a
    rule of its own, and the cut order stays the same whether or not such a cut is present. A
    cut that is constant on a flat ``bounds`` has no unit normal, so it joins no group.

    A redundancy step must not change the represented set. Keeping a cut is always safe,
    because a redundant cut excludes no point. Every tolerance therefore lies on the keep side.
    Detailed checks minimize each retained projection over the other bounded half-spaces. A
    successful minimum of at least the threshold plus the margin removes the cut. A smaller
    minimum keeps the cut, and its minimizer becomes the witness. Failed solves retain the cut
    without a witness.

    A witness stays valid while new cuts leave it on their retained side. Removing cuts never
    invalidates it. A region that adds one cut at a time therefore solves a linear program
    only for the new cut and for cuts whose witness the new cut excludes. A witness bounds the
    linear-program minimum from above, so in exact arithmetic it keeps exactly the cuts that
    the linear programs keep. The check accepts other cuts within the rounding allowance of the
    projection, ``max(10, d + 2) * eps`` times the magnitude of its terms for ``d`` active
    coordinates, as planar membership does. A decision can therefore differ from a new linear
    program only when the minimum lies within rounding of the threshold plus the margin.
    """

    if not np.isfinite(redundancy_margin) or redundancy_margin < 0:
        raise ValueError("redundancy_margin must be finite and nonnegative")
    if redundancy_proof not in ("screened", "per-cut"):
        raise ValueError("redundancy_proof must be 'screened' or 'per-cut'")
    supplied = (None,) * len(cuts) if witnesses is None else tuple(witnesses)
    if len(supplied) != len(cuts):
        raise ValueError("witnesses must have one entry per cut")
    active = np.flatnonzero(bounds.lower < bounds.upper)
    widths = bounds.upper - bounds.lower
    retained = [item[1:] for item in _equal_normal_cuts(cuts, bounds, supplied)]
    if not detailed or len(retained) <= 1:
        return tuple(item[0] for item in retained), tuple(item[3] for item in retained)

    # Rows encode ``rows @ unit_point >= thresholds`` with ``point = lower + widths * unit_point``.
    rows = np.stack([item[1] for item in retained])
    thresholds = np.asarray([item[2] for item in retained])
    # Witnesses in unit-box coordinates. Clipping maps a supplied point into the bounds; the
    # checks apply to that point.
    unit_witnesses = [
        None
        if item[3] is None
        else np.clip((item[3] - bounds.lower)[active] / widths[active], 0.0, 1.0)
        for item in retained
    ]
    proof_rule = (
        _per_cut_proof if redundancy_proof == "per-cut" or not active.size else _screened_proof
    )
    keep, unit_proofs = proof_rule(rows, thresholds, unit_witnesses, redundancy_margin)
    proofs: list[FloatArray | None] = []
    for item, unit_proof, supplied_unit in zip(retained, unit_proofs, unit_witnesses, strict=True):
        if unit_proof is None:
            proofs.append(None)
        elif unit_proof is supplied_unit:
            # A supplied witness that still holds stays as it was given.
            proofs.append(item[3])
        else:
            proof = bounds.lower.copy()
            proof[active] += widths[active] * np.clip(unit_proof, 0.0, 1.0)
            proof.setflags(write=False)
            proofs.append(proof)
    return (
        tuple(item[0] for item, kept in zip(retained, keep, strict=True) if kept),
        tuple(proof for proof, kept in zip(proofs, keep, strict=True) if kept),
    )


def _equal_normal_cuts(
    cuts: Sequence[PlanarCut],
    bounds: Box,
    witnesses: Sequence[FloatArray | None],
) -> list[tuple[int, PlanarCut, FloatArray, float, FloatArray | None]]:
    """Apply the equal-normal rule and return the retained cuts in unit-box form.

    Of the cuts whose unit normals in unit-box coordinates are bitwise equal, only the
    strictest one, with the largest threshold, stays, in its own input position. This is the
    cheap rule of :func:`prune_planar_cuts` and :func:`prune_planar_cuts_by_witness`.

    Parameters
    ----------
    cuts : sequence of PlanarCut
        Candidate half-spaces in the dimension of ``bounds``.
    bounds : Box
        Domain whose positive-width coordinates define the unit box.
    witnesses : sequence of FloatArray or None
        One stored witness entry per cut, passed through unchanged.

    Returns
    -------
    list of tuple
        One entry per retained cut, in input order: the input index of the cut, the cut, its
        unit row ``g`` over the positive-width coordinates, its threshold ``h`` of
        ``g @ u >= h`` in unit-box coordinates ``u``, and its witness entry. A cut that is
        constant on a flat domain keeps its zero coefficient row and its unscaled offset.

    Raises
    ------
    GeometryUnavailableError
        A unit-box coefficient or threshold is outside the floating-point range
        (status ``arithmetic-unavailable``).
    """
    # Each retained entry holds a cut, its unit direction, its unit-box threshold, and its witness.
    # The entries keep insertion order under integer keys. A dominated entry leaves, and its
    # stronger replacement joins at the end, as a list deletion and append would place it. The
    # replacement has the largest key so far, so the entries stay in input order.
    entries: dict[int, tuple[PlanarCut, FloatArray, float, FloatArray | None]] = {}
    # Exact unit normals map to the key of their retained entry. A dictionary lookup finds the
    # same entry as a comparison with every retained unit, in constant expected time.
    by_unit: dict[bytes, int] = {}
    active = np.flatnonzero(bounds.lower < bounds.upper)
    widths = bounds.upper - bounds.lower
    for key, (cut, witness) in enumerate(zip(cuts, witnesses, strict=True)):
        # Use the unscaled coefficients m = widths * w, so equal coefficients give a
        # bitwise-equal unit normal whatever the threshold.
        with np.errstate(over="ignore", invalid="ignore"):
            coefficients = (widths * cut.direction)[active]
            offset = float(np.sum((cut.anchor - bounds.lower) * cut.direction))
        if not (np.all(np.isfinite(coefficients)) and np.isfinite(offset)):
            raise GeometryUnavailableError(
                "planar normalization is outside the floating-point range",
                status="arithmetic-unavailable",
            )
        if not np.any(coefficients):
            # A cut that is constant on a flat domain has no unit normal, so it joins no group.
            entries[key] = (cut, coefficients, offset, witness)
            continue
        scale = float(np.max(np.abs(coefficients)))
        norm = float(np.linalg.norm(coefficients / scale))
        unit = coefficients / scale / norm
        threshold = offset / scale / norm
        # Adding zero turns -0.0 into 0.0, so the bytes are equal exactly when the values are.
        unit_key = (unit + 0.0).tobytes()
        parallel_key = by_unit.get(unit_key)
        if parallel_key is None:
            entries[key] = (cut, unit, threshold, witness)
            by_unit[unit_key] = key
        elif threshold > entries[parallel_key][2]:
            # The weaker cut leaves. The stronger cut stays in its own input position.
            del entries[parallel_key]
            entries[key] = (cut, unit, threshold, witness)
            by_unit[unit_key] = key
    return [(key, *entry) for key, entry in entries.items()]


#: Most evidence rows that :func:`prune_planar_cuts_by_witness` projects and tests in one block.
#: The search stops at the first block with a witness. The limit bounds the memory of one test;
#: it changes only time and memory, not a decision.
_WITNESS_BLOCK_ROWS = 4096


def prune_planar_cuts_by_witness(
    cuts: Sequence[PlanarCut],
    bounds: Box,
    evidence: ArrayLike,
    is_new: Sequence[bool],
    *,
    redundancy_margin: float = 1e-6,
    witnesses: Sequence[FloatArray | None] | None = None,
) -> tuple[tuple[PlanarCut, ...], tuple[FloatArray | None, ...]]:
    """Remove weaker equal-normal cuts, then remove without proof each older cut without a witness.

    First, the equal-normal rule of :func:`prune_planar_cuts` keeps the strictest of the cuts
    whose unit normals are bitwise equal. Then the function tests the remaining cuts one at a
    time, in input order, against the other cuts that are still kept. A cut keeps a supplied
    witness that still holds. Otherwise the function projects each evidence row orthogonally
    onto the plane of the cut and clips it to the bounds. The first projected row that holds
    becomes the witness of the cut. A cut with a witness stays. A cut of the current update
    (``is_new`` true) without a witness also stays. Every other cut without a witness is
    removed, without a linear program. A cut without another kept cut to test against stays
    with its supplied entry. This is the ``"witness"`` redundancy rule of
    :class:`PlanarRegion`.

    A point holds as a witness of a cut when it satisfies every other kept cut and its
    projection on the unit normal of the cut lies below the cut threshold plus
    ``redundancy_margin``. Without the cut, the region would accept that point at or beyond its
    plane, so a witness proves that the cut bounds the region.

    Parameters
    ----------
    cuts : sequence of PlanarCut
        Candidate half-spaces in the dimension of ``bounds``.
    bounds : Box
        Bounded domain. Projections are clipped to it.
    evidence : array_like, shape (n_rows, dimension)
        Finite rows that the search projects onto each plane, in search order. Zero rows are
        allowed; then only supplied witnesses and ``is_new`` keep cuts.
    is_new : sequence of bool
        One Boolean per cut. True marks a cut of the current update, which the rule never
        removes.
    redundancy_margin : float, default=1e-6
        Nonnegative finite margin in unit-box projection coordinates, that is, in fractions of
        the domain widths along the unit normal. A point is a witness only when its projection
        lies below the threshold plus this margin.
    witnesses : sequence of FloatArray or None, optional
        One entry per cut: a stored design point with shape ``(dimension,)``, or None. Each
        supplied point is clipped to the bounds and tested again before use. None, the
        default, supplies no witnesses.

    Returns
    -------
    cuts : tuple of PlanarCut
        Kept cuts, in input order.
    witnesses : tuple of FloatArray or None
        One entry per kept cut. After a test, an array is a design point that satisfies every
        other returned cut and whose projection on its own unit normal lies below its threshold
        plus ``redundancy_margin``. None means that no witness is known: a new cut without a
        witness. A cut without another kept cut to test against returns its supplied entry
        unchecked.

    Raises
    ------
    ValueError
        ``redundancy_margin`` is negative or not finite, ``is_new`` or ``witnesses`` does not
        have one entry per cut, an ``is_new`` entry is not Boolean, or ``evidence`` is not a
        finite matrix with one column per domain coordinate.
    GeometryUnavailableError
        A unit-box coefficient or threshold is outside the floating-point range
        (status ``arithmetic-unavailable``).

    Notes
    -----
    The function works in unit-box coordinates ``u = (x - lower) / widths`` over the
    positive-width coordinates, where cut ``i`` reads ``g_i @ u >= h_i`` with a unit row
    ``g_i``. The orthogonal projection of a row ``r`` onto that plane is
    ``r + g_i * (h_i - g_i @ r)``. The witness test is the one of :func:`prune_planar_cuts`: the
    other cuts accept the point within the rounding allowance of planar membership,
    ``max(10, d + 2) * eps`` times the magnitude of the terms for ``d`` unit coordinates, and
    the point lies below the threshold of the cut plus the margin. A stored witness is mapped
    back as ``lower + widths * u``; a coordinate with zero domain width takes ``lower``.

    A failed witness search does not prove redundancy. The evidence rows can miss a face of
    the region that a cut bounds, so the rule can remove a cut that still bounds the region.
    The region then grows beyond its former cuts and can accept bad designs. Removing a cut
    never invalidates the witness of a cut that the function kept before, because that witness
    then faces fewer constraints. Because the cuts are tested one at a time, a removal makes
    the tests of later cuts easier: a later cut can keep a witness that a simultaneous test
    against every cut would refuse. Keep the default ``"exact"`` rule of :class:`PlanarRegion`
    when the represented set must not change.
    """
    if not np.isfinite(redundancy_margin) or redundancy_margin < 0:
        raise ValueError("redundancy_margin must be finite and nonnegative")
    flags = tuple(is_new)
    if len(flags) != len(cuts) or not all(isinstance(flag, (bool, np.bool_)) for flag in flags):
        raise ValueError("is_new must contain one Boolean entry per cut")
    supplied = (None,) * len(cuts) if witnesses is None else tuple(witnesses)
    if len(supplied) != len(cuts):
        raise ValueError("witnesses must have one entry per cut")
    rows_of_evidence = as_float_array(evidence, name="evidence")
    if (
        rows_of_evidence.ndim != 2
        or rows_of_evidence.shape[1] != bounds.dimension
        or not np.all(np.isfinite(rows_of_evidence))
    ):
        raise ValueError("evidence must be a finite matrix with one column per domain coordinate")
    retained = _equal_normal_cuts(cuts, bounds, supplied)
    active = np.flatnonzero(bounds.lower < bounds.upper)
    widths = bounds.upper - bounds.lower
    if len(retained) <= 1:
        return tuple(item[1] for item in retained), tuple(item[4] for item in retained)
    rows = np.stack([item[2] for item in retained])
    thresholds = np.asarray([item[3] for item in retained])
    unit_evidence = (rows_of_evidence - bounds.lower)[:, active] / widths[active]
    keep = np.ones(len(retained), dtype=bool)
    proofs: list[FloatArray | None] = [item[4] for item in retained]
    for index, item in enumerate(retained):
        others = keep.copy()
        others[index] = False
        if not np.any(others):
            # No other kept cut can imply this one, so it stays with its supplied entry.
            continue
        stored = proofs[index]
        if stored is not None:
            point = np.clip((stored - bounds.lower)[active] / widths[active], 0.0, 1.0)
            if _witness_holds(rows, thresholds, index, others, point, redundancy_margin):
                continue
        found = _first_projected_witness(
            unit_evidence, rows, thresholds, index, others, redundancy_margin
        )
        if found is None:
            proofs[index] = None
            keep[index] = flags[item[0]]
        else:
            proof = bounds.lower.copy()
            proof[active] += widths[active] * found
            proof.setflags(write=False)
            proofs[index] = proof
    return (
        tuple(item[1] for item, kept in zip(retained, keep, strict=True) if kept),
        tuple(proof for proof, kept in zip(proofs, keep, strict=True) if kept),
    )


def _first_projected_witness(
    unit_evidence: FloatArray,
    rows: FloatArray,
    thresholds: FloatArray,
    index: int,
    others: BoolArray,
    margin: float,
) -> FloatArray | None:
    """Return the first evidence row, projected onto plane ``index``, that is its witness.

    Parameters
    ----------
    unit_evidence : FloatArray, shape (n_rows, d)
        Evidence rows in unit-box coordinates over the positive-width coordinates.
    rows, thresholds : ndarray
        Unit rows ``g`` and thresholds ``h`` of the cuts ``g @ u >= h``.
    index : int
        Cut whose plane receives the projections.
    others : ndarray of bool
        Cuts that a witness must satisfy.
    margin : float
        Redundancy margin.

    Returns
    -------
    FloatArray or None
        The projected point ``clip(r + g * (h - g @ r), 0, 1)`` of the first row ``r``, in row
        order, that passes the test of :func:`_witness_holds`. ``None`` when no row passes.

    Notes
    -----
    The rows are tested in blocks of :data:`_WITNESS_BLOCK_ROWS`, one matrix product per
    block, and the search stops at the first block with a witness. The block test is the test
    of :func:`_witness_holds` for every row of the block.
    """
    unit, threshold = rows[index], float(thresholds[index])
    allowance = planar_rounding_factor(rows.shape[1]) * np.finfo(float).eps
    other_rows, other_thresholds = rows[others], thresholds[others]
    for start in range(0, unit_evidence.shape[0], _WITNESS_BLOCK_ROWS):
        block = unit_evidence[start : start + _WITNESS_BLOCK_ROWS]
        projected: FloatArray = np.clip(block + np.outer(threshold - block @ unit, unit), 0.0, 1.0)
        rounding = allowance * (projected @ np.abs(other_rows).T + np.abs(other_thresholds))
        holds = np.all(projected @ other_rows.T - other_thresholds >= -rounding, axis=1) & (
            projected @ unit < threshold + margin
        )
        found = np.flatnonzero(holds)
        if found.size:
            witness: FloatArray = projected[found[0]]
            return witness
    return None


#: Most constraint rows of one block linear program of the screened redundancy proof. The limit
#: bounds the memory of one program; it changes only time and memory, not a decision.
_MAXIMUM_BLOCK_ROWS = 32768


def _witness_holds(
    rows: FloatArray,
    thresholds: FloatArray,
    index: int,
    others: BoolArray,
    point: FloatArray,
    margin: float,
) -> bool:
    """Return whether a unit-box point shows that cut ``index`` is needed.

    Parameters
    ----------
    rows, thresholds : ndarray
        Unit rows ``g`` and thresholds ``h`` of the cuts ``g @ u >= h``.
    index : int
        Cut to test.
    others : ndarray of bool
        Cuts that the point must satisfy.
    point : ndarray of shape (d,)
        Point in unit-box coordinates.
    margin : float
        Redundancy margin.

    Returns
    -------
    bool
        True when the point satisfies every other cut within the rounding allowance of planar
        membership, ``max(10, d + 2) * eps`` times the magnitude of the terms, and its
        projection on cut ``index`` lies below the threshold plus ``margin``.
    """
    allowance = planar_rounding_factor(rows.shape[1]) * np.finfo(float).eps
    other_rows, other_thresholds = rows[others], thresholds[others]
    rounding = allowance * (np.abs(other_rows) @ point + np.abs(other_thresholds))
    satisfies_others = bool(np.all(other_rows @ point - other_thresholds >= -rounding))
    return satisfies_others and float(rows[index] @ point) < thresholds[index] + margin


def _single_program(
    rows: FloatArray, thresholds: FloatArray, index: int, others: BoolArray
) -> tuple[float, FloatArray] | None:
    """Minimize the projection on cut ``index`` over the unit box and the other cuts.

    Parameters
    ----------
    rows, thresholds : ndarray
        Unit rows and thresholds of the cuts ``rows @ u >= thresholds``.
    index : int
        Objective cut.
    others : ndarray of bool
        Constraint cuts.

    Returns
    -------
    tuple of (float, ndarray) or None
        Minimum and minimizer in unit-box coordinates; ``None`` when the solver fails.
    """
    # SciPy loads at the first linear program, so importing designoptpy.sso stays light.
    from scipy.optimize import linprog

    result = linprog(
        rows[index],
        A_ub=-rows[others],
        b_ub=-thresholds[others],
        bounds=[(0.0, 1.0)] * rows.shape[1],
        method="highs",
    )
    if not result.success:
        return None
    return float(result.fun), np.asarray(result.x, dtype=float)


def _per_cut_proof(
    rows: FloatArray,
    thresholds: FloatArray,
    witnesses: Sequence[FloatArray | None],
    margin: float,
) -> tuple[BoolArray, list[FloatArray | None]]:
    """Decide the cuts in input order with one linear program per cut without a witness.

    Parameters
    ----------
    rows, thresholds : ndarray
        Unit rows and thresholds of the cuts ``rows @ u >= thresholds``.
    witnesses : sequence of ndarray or None
        Supplied witness of each cut in unit-box coordinates.
    margin : float
        Redundancy margin.

    Returns
    -------
    keep : ndarray of bool
        Cuts that stay.
    proofs : list of ndarray or None
        Witness of each cut in unit-box coordinates; the supplied object when it still holds.

    Notes
    -----
    Cut ``i`` is tested against the cuts that are kept at its turn. A supplied witness that
    still holds keeps it. Otherwise a linear program minimizes its projection over the other
    cuts and the unit box. A minimum of at least its threshold plus ``margin`` removes it; a
    smaller minimum keeps it, and the minimizer becomes its witness. A failed solve keeps it
    without a witness, and a cut without another kept cut stays.
    """
    keep = np.ones(rows.shape[0], dtype=bool)
    proofs = list(witnesses)
    for index, witness in enumerate(witnesses):
        others = keep.copy()
        others[index] = False
        if witness is not None and _witness_holds(rows, thresholds, index, others, witness, margin):
            continue
        proofs[index] = None
        if not np.any(others):
            continue
        solved = _single_program(rows, thresholds, index, others)
        if solved is None:
            continue
        minimum, point = solved
        # The other cuts imply this cut with at least the margin, so it excludes no point.
        if minimum >= thresholds[index] + margin:
            keep[index] = False
        else:
            proofs[index] = point
    return keep, proofs


def _weak_duality_bound(
    objective: FloatArray,
    block_rows: FloatArray,
    block_thresholds: FloatArray,
    multipliers: FloatArray,
) -> float:
    """Return a guaranteed lower bound of ``objective @ u`` over the unit box and some cuts.

    Parameters
    ----------
    objective : ndarray of shape (d,)
        Unit row ``g`` of the objective cut.
    block_rows, block_thresholds : ndarray
        Rows ``G`` and thresholds ``h`` of the constraint cuts ``G @ u >= h``, with shapes
        ``(n_rows, d)`` and ``(n_rows,)``. ``n_rows`` can be zero.
    multipliers : ndarray of shape (n_rows,)
        Nonnegative multipliers ``y``, one per constraint row.

    Returns
    -------
    float
        A value that is at most the minimum of ``g @ u`` over ``0 <= u <= 1`` and
        ``G @ u >= h``, also in floating-point arithmetic. Without rows it is the box minimum
        ``sum(min(g, 0))`` less its rounding allowance.

    Notes
    -----
    For multipliers ``y >= 0`` and every feasible ``u``,
    ``g @ u = (g - y @ G) @ u + y @ G @ u >= sum(min(g - y @ G, 0)) + y @ h``, because
    ``0 <= u <= 1``. The right side is a lower bound for any ``y >= 0`` (weak duality); at
    exact optimal multipliers it equals the minimum (strong duality). Solver multipliers
    therefore give a bound that solver error can weaken but not make wrong. The function
    subtracts a rounding allowance of ``(n_rows + d + 2) * eps`` times the sum of the
    magnitudes of the terms, so the bound also holds in floating-point arithmetic.
    """
    reduced = objective - multipliers @ block_rows
    magnitude = (
        multipliers @ np.abs(block_thresholds)
        + np.sum(np.abs(objective))
        + np.sum(multipliers @ np.abs(block_rows))
    )
    allowance = (block_rows.shape[0] + objective.size + 2) * np.finfo(float).eps * magnitude
    return float(multipliers @ block_thresholds + np.sum(np.minimum(reduced, 0.0)) - allowance)


def _block_program_bounds(
    rows: FloatArray,
    thresholds: FloatArray,
    objectives: Sequence[int],
    masks: Sequence[BoolArray],
) -> tuple[FloatArray, FloatArray, FloatArray | None, list[FloatArray] | None]:
    """Bound several cut projections with one block-diagonal linear program.

    Block ``b`` minimizes ``rows[objectives[b]] @ u`` over the unit box and the cuts selected by
    ``masks[b]``. The blocks share no variable, so one program solves all of them: the optimum
    of the sum is the sum of the block optima, and each block of the solution is optimal.

    Parameters
    ----------
    rows, thresholds : ndarray
        Unit rows and thresholds of the cuts ``rows @ u >= thresholds``.
    objectives : sequence of int
        Objective cut of each block.
    masks : sequence of ndarray of bool
        Constraint cuts of each block.

    Returns
    -------
    bounds : ndarray
        Guaranteed lower bound of each block minimum (:func:`_weak_duality_bound`); ``-inf``
        when the solver fails.
    values : ndarray
        Objective of each block at its point; ``inf`` when the solver fails.
    points : ndarray of shape (n_blocks, d) or None
        Minimizing point of each block; ``None`` when the solver fails.
    multipliers : list of ndarray or None
        Nonnegative multipliers of each block, one per row of ``rows[masks[b]]`` in that
        order; ``None`` when the solver fails.

    Notes
    -----
    Each block extracts its rows once, for the program and for its bound. When no block has a
    constraint row, every block minimum is the box minimum: ``u_j = 1`` where the objective
    entry is negative and ``u_j = 0`` otherwise. The function then uses this closed form and
    calls no solver, so this case cannot fail. The bounds are the same values that the
    solver multipliers give, because without rows a bound does not read the solver result.
    """
    count, dimension = len(objectives), rows.shape[1]
    objective_rows = rows[list(objectives)]
    block_rows = [rows[mask] for mask in masks]
    block_thresholds = [thresholds[mask] for mask in masks]
    if not any(block.shape[0] for block in block_rows):
        points = np.asarray(objective_rows < 0.0, dtype=float)
        multipliers = [np.empty(0) for _ in range(count)]
    else:
        # SciPy loads at the first linear program, so importing designoptpy.sso stays light.
        from scipy.optimize import linprog
        from scipy.sparse import block_diag, coo_array

        result = linprog(
            objective_rows.reshape(-1),
            A_ub=block_diag([coo_array(-block) for block in block_rows], format="csr"),
            b_ub=np.concatenate([-block for block in block_thresholds]),
            bounds=(0.0, 1.0),
            method="highs",
        )
        if not result.success:
            return np.full(count, -np.inf), np.full(count, np.inf), None, None
        points = np.asarray(result.x, dtype=float).reshape(count, dimension)
        solver_multipliers = np.maximum(-np.asarray(result.ineqlin.marginals, dtype=float), 0.0)
        ends = np.cumsum([block.shape[0] for block in block_rows])
        multipliers = np.split(solver_multipliers, ends[:-1])
    values = np.sum(objective_rows * points, axis=1)
    bounds = np.array(
        [
            _weak_duality_bound(objective, block, block_threshold, y)
            for objective, block, block_threshold, y in zip(
                objective_rows, block_rows, block_thresholds, multipliers, strict=True
            )
        ],
        dtype=float,
    )
    return bounds, values, points, multipliers


def _screened_proof(
    rows: FloatArray,
    thresholds: FloatArray,
    witnesses: Sequence[FloatArray | None],
    margin: float,
) -> tuple[BoolArray, list[FloatArray | None]]:
    """Decide the cuts as :func:`_per_cut_proof` does, with most decisions from block programs.

    Parameters
    ----------
    rows, thresholds : ndarray
        Unit rows and thresholds of the cuts ``rows @ u >= thresholds``.
    witnesses : sequence of ndarray or None
        Supplied witness of each cut in unit-box coordinates.
    margin : float
        Redundancy margin.

    Returns
    -------
    keep : ndarray of bool
        Cuts that stay.
    proofs : list of ndarray or None
        Witness of each cut in unit-box coordinates; the supplied object when it still holds.

    Notes
    -----
    The proof runs four steps:

    1. Witnesses. A supplied witness that holds against all other cuts keeps its cut. It
       holds later too, because removals only enlarge the region of a test. These kept cuts
       form the set ``K``; the other cuts are the candidates.
    2. Screen. One block program bounds the projection of every candidate over the unit box
       and ``K`` (:func:`_block_program_bounds`). The region of each test lies inside that
       region, because ``K`` is never removed. A bound of at least the threshold plus
       ``2 * margin`` therefore proves the candidate redundant for every test order. Such a cut
       never bounds the region of another test, so these cuts leave at once. When ``K`` is
       empty, the bounds are the closed-form box minima and no solver runs.
    3. Joint bounds. For the remaining candidates, in input order and in blocks of at most
       :data:`_MAXIMUM_BLOCK_ROWS` constraint rows, one block program solves the test of each
       candidate with the cuts kept at the start of the block. It gives a point, a lower
       bound, and multipliers per test.
    4. Tests, in input order. A point strictly beyond its cut keeps the cut, because a later
       removal only enlarges the region of the test; the point becomes the witness. A lower
       bound of at least the threshold plus ``2 * margin`` removes the cut. A removal makes the
       stored bounds of the later tests of the block out of date, because their multipliers
       can weight the removed cut. After a removal, each later bound is therefore recomputed
       from its multipliers of the cuts that remain (:func:`_weak_duality_bound`). That is
       again a lower bound of its test, now over the enlarged region. Every test that its
       bound does not decide solves its own program, as the per-cut proof does.

    Agreement with the per-cut proof: a removal here needs a proven minimum of at least the
    threshold plus ``2 * margin``, and the per-cut proof removes at a computed minimum of at
    least the threshold plus ``margin``. A keep by a point needs a minimum below the threshold,
    and the per-cut proof keeps below the threshold plus ``margin``. The decisions
    can therefore differ only when a program misses its minimum by more than ``margin``, the
    error that the margin is chosen to exceed, or when a program of the per-cut proof fails:
    the per-cut proof then keeps the cut, and a proven bound here can remove it. The
    witnesses can differ, but a witness only keeps a cut that its program also keeps. As in
    the per-cut proof, a cut that has no other kept cut at its turn stays: only the last cut
    can meet this case, when every earlier cut left.
    """
    count = rows.shape[0]
    keep = np.ones(count, dtype=bool)
    proofs: list[FloatArray | None] = list(witnesses)
    decided = np.zeros(count, dtype=bool)
    for index, witness in enumerate(witnesses):
        others = np.ones(count, dtype=bool)
        others[index] = False
        if witness is not None and _witness_holds(rows, thresholds, index, others, witness, margin):
            decided[index] = True
        else:
            proofs[index] = None
    candidates = [index for index in range(count) if not decided[index]]

    # Step 2: the screen over the unit box and the witnessed cuts.
    if len(candidates) >= 2:
        screened: list[int] = []
        per_block = max(1, _MAXIMUM_BLOCK_ROWS // max(1, int(np.count_nonzero(decided))))
        for start in range(0, len(candidates), per_block):
            block = candidates[start : start + per_block]
            # Without a witnessed cut the screen has no rows, and its bounds are the closed-form
            # box minima: the screen then calls no solver.
            lower_bounds, _, _, _ = _block_program_bounds(
                rows, thresholds, block, [decided] * len(block)
            )
            screened.extend(
                index
                for index, bound in zip(block, lower_bounds, strict=True)
                if bound - thresholds[index] >= 2.0 * margin
            )
        keep[screened] = False
        candidates = [index for index in candidates if keep[index]]

    # Steps 3 and 4: joint bounds with the current cuts, then the tests in input order.
    position = 0
    while position < len(candidates):
        per_block = max(1, _MAXIMUM_BLOCK_ROWS // max(1, int(np.count_nonzero(keep)) - 1))
        block = candidates[position : position + per_block]
        position += len(block)
        masks = []
        for index in block:
            mask = keep.copy()
            mask[index] = False
            masks.append(mask)
        multipliers: list[FloatArray] | None = None
        if len(block) >= 2:
            lower_bounds, values, points, multipliers = _block_program_bounds(
                rows, thresholds, block, masks
            )
        else:
            lower_bounds, values, points = np.full(1, -np.inf), np.full(1, np.inf), None
        removed_in_block = False
        for offset, index in enumerate(block):
            others = keep.copy()
            others[index] = False
            if not np.any(others):
                continue
            if points is not None and values[offset] - thresholds[index] < 0.0:
                # A point of the test region lies strictly beyond the cut, so the cut is needed.
                # A point exactly on the cut proves nothing: with a zero margin, the per-cut
                # proof removes a cut whose minimum equals its threshold.
                proofs[index] = points[offset]
                continue
            bound = float(lower_bounds[offset])
            if removed_in_block and multipliers is not None:
                # A removal made the stored bound out of date: it can weight a removed cut.
                # The multipliers of the cuts that remain still bound the enlarged test.
                remaining = keep[masks[offset]]
                bound = _weak_duality_bound(
                    rows[index], rows[others], thresholds[others], multipliers[offset][remaining]
                )
            if bound - thresholds[index] >= 2.0 * margin:
                keep[index] = False
                removed_in_block = True
                continue
            solved = _single_program(rows, thresholds, index, others)
            if solved is None:
                continue
            minimum, point = solved
            if minimum >= thresholds[index] + margin:
                keep[index] = False
                removed_in_block = True
            else:
                proofs[index] = point
    if count and not np.any(keep):
        # The per-cut proof keeps the last cut when every earlier cut left: it has no other
        # cut to imply it at its turn.
        keep[-1] = True
        proofs[-1] = None
    return keep, proofs


@dataclass(frozen=True, slots=True, eq=False)
class PlanarRegion(ImmutableArrayRecord):
    """Candidate region formed by a design box and planar half-space cuts.

    The region is the intersection of ``bounds``, the envelope box, and every
    :class:`PlanarCut`. The envelope is ``sampling_bounds`` when set, else the tight box of the
    in-domain inside evidence. ``definition=None`` without cuts and with ``sampling_bounds`` is a
    pending region made by :meth:`initialize_from_box`: it is exactly that box, and its
    ``measure`` is the box measure. ``definition=None`` without ``sampling_bounds`` denotes an
    uninitialized region. Otherwise ``measure`` is a repeatable Monte Carlo estimate (local seed
    zero), not an analytic polytope volume. Redundancy options control exact equal-normal
    pruning and the detailed check while constructing read-only replacement regions during
    update/growth operations. The default detailed check, ``redundancy_rule="exact"``, uses
    bounded linear-program proofs. The opt-in ``"witness"`` rule removes older cuts without a
    proof.
    A half-space contains one side of a plane. Their intersection forms a convex polytope.
    Monte Carlo volume multiplies sampling-box volume by the observed inside fraction using a fixed
    random seed.

    Attributes
    ----------
    bounds : Box
        Read-only outer design bounds.
    cuts : tuple[PlanarCut, ...]
        Selected or accumulated planar cuts in component order.
    definition : RegionDefinition | None
        Retained region data. ``None`` means the region has not been generated.
    tolerance : float | None
        Nonnegative numerical tolerance. If ``None``, the region uses a default based on the
        numeric scale.
        Proposals replay their removal masks with this membership tolerance.
    measure_samples : int | None
        Monte Carlo row count; ``None`` uses the configured factor times evidence rows.
    sampling_bounds : Box | None
        Explicit envelope inside ``bounds``. Membership uses it directly. Proposals use it
        tightened by the cuts (:attr:`sampling_box`). ``None`` uses the tight box of the
        in-domain inside evidence, or ``bounds`` without evidence. Updates of a region with an
        envelope, and growth, always store an explicit envelope.
    normalize_growth_direction : bool
        If true, scale position-based growth directions by the design-domain
        widths before Euclidean normalization.
    check_redundant_trimming_growth : bool
        If true, remove cuts with exactly equal unit normals, keeping the strictest, after
        moving them during :meth:`expanded`. Growth runs no detailed linear-program check and
        does not advance the check cadence.
    check_redundant_trimming_update : bool
        If true, honor ``prune_redundant`` during :meth:`updated`; if false,
        append cuts without update-time redundancy pruning.
    check_duplicate_points_growth : bool
        If true, remove duplicate evidence rows after generating grown points
        and cut anchors.
    check_duplicate_points_update : bool
        If true, remove duplicate evidence rows after merging an update with
        prior samples and cut anchors.
    check_redundancy_cadence : int
        Number of cut-adding updates between detailed-check opportunities, default five.
        An update counts when the region has at least two cuts before equal-normal pruning.
        Evidence refreshes and growth steps do not count. A larger cadence saves linear programs.
        Between checks, the region can then keep cuts that later cuts made redundant. Such a cut
        excludes no point. Its anchor still joins later evidence, and growth moves it with
        the other cuts. A larger cadence can therefore change later iterations and final region
        quality. A cadence of one gives the earlier, more thorough policy. The default of
        five is a time choice; no measurement in this package shows that it keeps the region
        quality of a cadence of one.
    perform_detailed_redundancy_check : bool
        If true, run the detailed redundancy check of ``redundancy_rule`` after the cheap
        equal-normal check, at a cadence opportunity of an update that adds cuts. Under the
        default ``"exact"`` rule this is bounded half-space redundancy pruning with linear
        programs. Under ``"witness"`` it is the projected-witness search, which removes older
        cuts without proof. New cuts can make earlier cuts redundant; an update without new
        cuts or a growth step runs no detailed check.
    measure_estimation_factor : int
        Multiplier used to derive the measure-estimation sample count.
    growth_direction_type : str
        ``plane-direction`` moves each anchor along the outward unit normal of its plane in
        unit-domain coordinates, so every plane moves outward by exactly ``growth_rate``
        (see :meth:`expanded`). ``away-from-center`` uses the displacement from the inside
        centroid, in unit-domain or physical coordinates.
    compute_variant_score : bool
        If false (the default), the score is the largest cut deficit. If true,
        ``variant_score_policy`` scores the cut deficits. By default, the score is the negative
        geometric mean of inside margins or the Euclidean norm of positive outside violations.
        Both preserve membership; :meth:`classify` combines the cut score with the selected
        box score.
    variant_score_policy : DeficitScoringPolicy | None
        Weights and scorers of the variant score, used only when ``compute_variant_score`` is
        true. ``None``, the default, selects ``DeficitScoringPolicy()``. A per-requirement weight
        vector needs one weight per cut.
    redundancy_check_count : int
        Number of cut-adding update checks since the detailed-check cadence restarted.
    shape_definition : str
        Rows marked as shape evidence: ``none`` (default), ``extremes``, or
        ``extremes-and-anchors``. Matching ignores letter case. Shape rows are completed into
        full designs that component trimming tries to retain. More shape rows can keep larger
        regions and require more sampling work. This choice changes seeded search paths but
        does not change the represented geometry. The value ``extremes-and-anchors`` selects the
        earlier policy. The default ``none`` uses the least sampling work; another problem can
        favor shape rows.
    trimming_options : PlanarTrimmingOptions
        Read-only validated removal-proposal settings owned by this region.
    move_witnesses_on_growth : bool
        If true, the default, :meth:`expanded` moves each non-redundancy witness with the
        anchor of its cut instead of discarding it (see :meth:`_moved_witnesses`). The first
        detailed check after growth then solves programs mainly for the new cuts and for the
        cuts whose moved witness fails. False discards the witnesses at growth, so that check
        proves every cut again with linear programs. Every moved point is tested again before
        use, so in exact arithmetic the retained cuts are the same. In floating-point
        arithmetic a cut within rounding of redundancy can stay where a linear program would
        remove it, so cut counts, evidence, and seeded later iterations can differ at rounding
        level. DesignOptRs moves the witnesses by default too.
    extended_update_proof_reuse : bool
        If true, :meth:`updated` reuses stored proof points beyond the reference policy instead
        of solving linear programs again. Two points are reused: the anchor of each new cut is
        offered as its witness, and a chain of updates keeps the coordinate-bound optima of the
        last solved :attr:`sampling_box`, also through updates whose box nobody read. The
        default false keeps the reference policy. With true, a detailed check solves programs
        mainly for the cuts whose stored point fails, and the first sampling box after a chain
        solves programs only for the optima that a cut of the chain excludes. Every point is
        tested again before use, so in exact arithmetic the retained cuts and the sampling box
        are the same. Tradeoff: in floating-point arithmetic a cut within rounding of
        redundancy can stay where a linear program would remove it, and a reused coordinate
        bound keeps the value of its earlier solve instead of a new solve. Cut counts,
        evidence, proposal boxes, measure samples, and seeded later iterations can then differ
        at rounding level.
    redundancy_rule : str
        Rule of the detailed check for the cuts without a valid stored witness. Matching
        ignores letter case. ``"exact"``, the default, removes a cut only when a linear-program
        proof shows that the domain and the other cuts imply it by at least the
        ``redundancy_margin`` of :meth:`updated`. The region then never changes. ``"witness"``
        (opt-in) solves no linear program: it projects the witness rows of ``witness_source``
        onto the plane of each cut and keeps a cut whose projected row is a witness. It removes,
        without proof, each cut without a witness that existed before the current update. The
        cuts of the current update always stay. See :func:`prune_planar_cuts_by_witness`.
        A witness proves that a cut bounds the region, so a kept cut is needed. A failed
        search proves nothing: the rows can miss a face of the region that the cut bounds.
        Tradeoff: the witness rule can remove cuts that still bound the region. The region
        then grows beyond its former cuts and accepts designs that the removed cuts excluded,
        and these designs can be bad. Membership, measure, later trimming, and run statuses
        can then change. When the rule removes a cut, the result also discards the stored
        coordinate-bound optima of :attr:`sampling_box`, because the region can grow. Its
        effect on run time and region quality was not measured in this package.
    witness_source : str
        Rows that the ``"witness"`` rule projects onto each plane. It has an effect only when
        ``redundancy_rule="witness"``; the exact rule finds its witnesses with linear programs
        and reads no projected rows. Matching ignores letter case. ``"evidence"``, the default,
        uses every row of the stored definition before the update, then the new rows of the
        update, then the anchors of the cuts that remain after the equal-normal rule.
        ``"anchors"`` uses only those anchors, in cut order, including the anchor of each new
        cut. An anchor lies on its own plane. Tradeoff: ``"anchors"`` projects fewer rows, so
        the search costs less work. For a cut tested against the same other cuts, a subset of
        the rows finds no witness that the full rows miss, so ``"anchors"`` usually removes more
        older cuts without proof and gives a larger region. This is a tendency, not a guarantee
        for each cut, because a removal makes the tests of later cuts easier.

    Notes
    -----
    A region made by :meth:`updated` or :meth:`expanded` also keeps the non-redundancy
    witnesses that its last redundancy pruning returned. It keeps one per cut, or none at all
    (see :func:`prune_planar_cuts`). This private state is set once when the region is made
    and is not compared. The next update passes the witnesses back, so a detailed check
    solves linear programs only for new cuts and for cuts whose witness a new cut excludes.
    Each witness is checked again before use, so under the default ``"exact"`` rule the state
    changes only the run time in exact arithmetic, not the results. Under the ``"witness"``
    rule a stored witness that still holds keeps its cut even when no projected row is a
    witness, so the stored state can also change the kept cuts. Growth moves the witnesses
    with their cuts, unless ``move_witnesses_on_growth`` is false. New cuts start without a
    witness, unless ``extended_update_proof_reuse`` is true.
    Coordinate-bound optima are also retained after a sampling-box solve, so later updates
    can keep bounds with feasible optima. An update passes them on only when its source has
    computed its sampling box, unless ``extended_update_proof_reuse`` is true.
    ``dataclasses.replace`` and the other construction routes start without witnesses or
    coordinate-bound optima. At first use, the region also keeps its stacked cut matrices for
    membership queries, its evidence envelope, and its last :meth:`convex_hull` result. The
    fields determine these values, so they change only the work, and they are not compared.
    """

    bounds: Box
    cuts: tuple[PlanarCut, ...] = ()
    definition: RegionDefinition | None = None
    tolerance: float | None = None
    measure_samples: int | None = None
    sampling_bounds: Box | None = None
    normalize_growth_direction: bool = True
    check_redundant_trimming_growth: bool = False
    check_redundant_trimming_update: bool = True
    check_duplicate_points_growth: bool = False
    check_duplicate_points_update: bool = True
    check_redundancy_cadence: int = 5
    perform_detailed_redundancy_check: bool = True
    measure_estimation_factor: int = 10
    growth_direction_type: str = "plane-direction"
    compute_variant_score: bool = False
    variant_score_policy: DeficitScoringPolicy | None = None
    redundancy_check_count: int = 0
    trimming_options: PlanarTrimmingOptions = field(default_factory=PlanarTrimmingOptions)
    shape_definition: str = "none"
    move_witnesses_on_growth: bool = True
    extended_update_proof_reuse: bool = False
    redundancy_rule: str = "exact"
    witness_source: str = "evidence"

    _measure_cache: float | None = field(default=None, init=False, repr=False, compare=False)
    # Inside counts of the Monte Carlo estimates, keyed by sample count and seed.
    _estimate_cache: dict[tuple[int, int], int] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
        metadata={"immutable": "opaque"},
    )
    _sampling_cache: Box | None = field(default=None, init=False, repr=False, compare=False)
    # The tight box of the in-domain inside evidence, when it is the envelope.
    _envelope_cache: Box | None = field(default=None, init=False, repr=False, compare=False)
    # Read-only stacked anchors and directions of the cuts, for membership queries.
    _cut_arrays: tuple[FloatArray, FloatArray] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    # Optimal points certify unchanged coordinate bounds after a cut-adding update.
    _sampling_points: FloatArray | None = field(default=None, init=False, repr=False, compare=False)
    _sampling_previous_box: Box | None = field(default=None, init=False, repr=False, compare=False)
    # Cuts added since the stored optima were solved. Only they can exclude a stored optimum.
    _sampling_new_cuts: tuple[PlanarCut, ...] = field(
        default=(), init=False, repr=False, compare=False
    )
    _redundancy_witnesses: tuple[FloatArray | None, ...] = field(
        default=(), init=False, repr=False, compare=False
    )
    # The last convex_hull reconstruction: its tolerance and fixed-value bytes, its plane-choice
    # count, and its read-only result.
    _hull_cache: (
        tuple[tuple[float, bytes], int, tuple[FloatArray, IntArray, float | None]] | None
    ) = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data.

        No call-time inputs.

        The method reads the region bounds, definition, planar cuts, growth flags, and work
        controls. It requires matching cut dimensions, an optional finite nonnegative
        tolerance, positive work counts, and a nonnegative redundancy-check count. It
        normalizes binary flags, the growth selector, and the text selectors
        ``shape_definition``, ``redundancy_rule``, and ``witness_source``; a text selector of
        another type raises ``TypeError``, and an unknown value raises ``ValueError``. A
        sampling box must lie inside the domain. Read-only copies keep cut geometry stable;
        validation does not prove a positive-volume intersection.

        Returns
        -------
        None
            No return value.
        """
        _validate_region_fields(self.bounds, self.definition)
        if not isinstance(self.trimming_options, PlanarTrimmingOptions):
            raise TypeError("trimming_options must be PlanarTrimmingOptions")
        if self.tolerance is not None and (not np.isfinite(self.tolerance) or self.tolerance < 0):
            raise ValueError("tolerance must be finite and nonnegative or None")
        if self.measure_samples is not None:
            object.__setattr__(
                self,
                "measure_samples",
                validate_integer(self.measure_samples, "measure_samples", minimum=1),
            )
        for name in ("check_redundancy_cadence", "measure_estimation_factor"):
            object.__setattr__(self, name, validate_integer(getattr(self, name), name, minimum=1))
        if self.variant_score_policy is not None and not isinstance(
            self.variant_score_policy, DeficitScoringPolicy
        ):
            raise TypeError("variant_score_policy must be DeficitScoringPolicy or None")
        if self.redundancy_check_count < 0:
            raise ValueError("redundancy_check_count must be nonnegative")
        for name in (
            "normalize_growth_direction",
            "check_redundant_trimming_growth",
            "check_redundant_trimming_update",
            "check_duplicate_points_growth",
            "check_duplicate_points_update",
            "perform_detailed_redundancy_check",
            "compute_variant_score",
            "move_witnesses_on_growth",
            "extended_update_proof_reuse",
        ):
            object.__setattr__(self, name, _binary_logical(getattr(self, name), name))
        normalized_growth = self.growth_direction_type.casefold().replace("_", "-")
        if normalized_growth not in {"plane-direction", "away-from-center"}:
            raise ValueError("growth_direction_type must be plane-direction or away-from-center")
        object.__setattr__(self, "growth_direction_type", normalized_growth)
        if not isinstance(self.shape_definition, str):
            raise TypeError("shape_definition must be a string")
        shape_definition = self.shape_definition.casefold()
        if shape_definition not in {"none", "extremes", "extremes-and-anchors"}:
            raise ValueError("shape_definition must be none, extremes, or extremes-and-anchors")
        object.__setattr__(self, "shape_definition", shape_definition)
        if not isinstance(self.redundancy_rule, str):
            raise TypeError("redundancy_rule must be a string")
        redundancy_rule = self.redundancy_rule.casefold()
        if redundancy_rule not in {"exact", "witness"}:
            raise ValueError("redundancy_rule must be exact or witness")
        object.__setattr__(self, "redundancy_rule", redundancy_rule)
        if not isinstance(self.witness_source, str):
            raise TypeError("witness_source must be a string")
        witness_source = self.witness_source.casefold()
        if witness_source not in {"evidence", "anchors"}:
            raise ValueError("witness_source must be evidence or anchors")
        object.__setattr__(self, "witness_source", witness_source)
        if self.sampling_bounds is not None:
            _validate_contained_box(self.bounds, self.sampling_bounds, "sampling_bounds")
        if any(not isinstance(cut, PlanarCut) for cut in self.cuts):
            raise TypeError("cuts must contain PlanarCut records")
        if any(cut.anchor.size != self.bounds.dimension for cut in self.cuts):
            raise ValueError("planar cut dimensions differ from the region")
        object.__setattr__(self, "cuts", tuple(self.cuts))
        ImmutableArrayRecord.__post_init__(self)

    def _envelope_box(self) -> Box:
        """Return the envelope box that the default membership requires.

        No call-time inputs.

        Returns
        -------
        Box
            ``sampling_bounds`` when set. Otherwise the tight box of the in-domain inside
            evidence, or ``bounds`` without a definition.

        Raises
        ------
        ValueError
            The region has a definition but neither ``sampling_bounds`` nor an in-domain
            inside row, so it has no envelope.
        """
        if self.sampling_bounds is not None:
            return self.sampling_bounds
        if self.definition is None:
            return self.bounds
        # The region is immutable, so its evidence box is computed once. A region without an
        # envelope raises here on every call, because the error stores nothing.
        envelope = self._envelope_cache
        if envelope is None:
            envelope = _inside_evidence_box(self.definition, self.bounds)
            object.__setattr__(self, "_envelope_cache", envelope)
        return envelope

    @property
    def sampling_box(self) -> Box:
        """Return the envelope tightened by available cut bounds.

        No call-time inputs.

        The envelope is ``sampling_bounds`` when set. Otherwise it is the tight box of the
        in-domain inside evidence, or ``bounds`` without a definition.

        Returns
        -------
        Box
            Envelope tightened by axis-aligned cuts or bounded linear programs when those
            calculations succeed.

        Raises
        ------
        ValueError
            The region has a definition but neither ``sampling_bounds`` nor an in-domain
            inside row, so it has no envelope.

        Notes
        -----
        Coordinate extrema of the cut intersection provide a smaller proposal box.
        Failed or unavailable calculations retain the original envelope.
        Membership still tests the cuts, so this fallback does not certify an empty region.
        Proposals, Monte Carlo measure samples, growth, updates, and plots use this box.
        Membership does not: :meth:`classify` tests the envelope itself. This box depends on
        the configured ``tolerance``, so a membership test against it would reject points that
        a larger query tolerance accepts.

        A positive ``tolerance`` accepts ``x @ w >= a @ w - tolerance`` at each cut. That is the
        half-space of the shifted anchor ``a - tolerance * w / (w @ w)``. The box is tightened
        with these shifted cuts, so it keeps the whole accepted set of the default membership.
        A row that every cut accepts within the tolerance is not outside the box. Proposals and
        measure samples drawn from the box therefore cover the region. An update keeps the
        envelope, not this box, and recomputes this box from the envelope and the new cuts. The
        linear-program rounding of this box therefore never changes a membership label.

        Each successful linear program also stores its optimal point. After new cuts arrive,
        a stored point that satisfies them still attains its coordinate bound. The new region
        is a subset of the old one and contains that point. The stored point is tested only
        against the cuts added since its solve, because only a new cut can exclude it. An
        optimum usually lies on an earlier plane, where a test against all cuts would fail by
        rounding and repeat a solve. Only excluded optima need another
        solve. Removing a cut with positive ``tolerance`` discards this proof state, since the
        accepted set can then enlarge. Lazy construction without prior optima solves every
        bound. This state affects the work and rounding of the bounds, not membership.
        """
        if self._sampling_cache is not None:
            return self._sampling_cache
        previous_points = self._sampling_points
        # Direct and fallback paths have no complete set of certified coordinate optima.
        # Only a successful full-dimensional program path installs replacement proof points.
        object.__setattr__(self, "_sampling_points", None)
        envelope = self._envelope_box()
        if not self.cuts:
            return envelope
        cuts = self.cuts
        new_cuts = self._sampling_new_cuts
        if self.tolerance is not None and self.tolerance > 0.0:
            tolerance = self.tolerance

            def shifted(cut: PlanarCut) -> PlanarCut:
                """Return the half-space that a positive membership tolerance accepts.

                Parameters
                ----------
                cut : PlanarCut
                    Stored cut.

                Returns
                -------
                PlanarCut
                    The cut with its anchor moved by ``tolerance`` to the removed side.
                """
                return PlanarCut(
                    cut.anchor - tolerance * cut.direction / float(cut.direction @ cut.direction),
                    cut.inward_normal,
                    cut.normalization,
                )

            cuts = tuple(shifted(cut) for cut in self.cuts)
            new_cuts = tuple(shifted(cut) for cut in new_cuts)
        if all(np.count_nonzero(cut.direction) == 1 for cut in cuts):
            lower, upper = envelope.lower.copy(), envelope.upper.copy()
            for cut in cuts:
                cut_axis = int(np.flatnonzero(cut.direction)[0])
                if cut.direction[cut_axis] > 0.0:
                    lower[cut_axis] = max(lower[cut_axis], cut.anchor[cut_axis])
                else:
                    upper[cut_axis] = min(upper[cut_axis], cut.anchor[cut_axis])
            if np.any(lower > upper):
                return envelope
            value = Box(lower, upper)
            object.__setattr__(self, "_sampling_cache", value)
            return value
        active = np.flatnonzero(envelope.lower < envelope.upper)
        try:
            matrix, thresholds, empty = normalized_halfspaces(
                cuts, envelope, envelope.lower, active, 0.0, self.bounds
            )
        except GeometryUnavailableError:
            return envelope
        if empty or not active.size or not matrix.shape[0]:
            return envelope
        lower_unit, upper_unit = np.zeros(self.bounds.dimension), np.ones(self.bounds.dimension)
        limits = [(0.0, 1.0)] * active.size
        # Expand the numerical envelope by rounding allowance. The cuts
        # still determine membership; LP rounding cannot exclude a boundary.
        rounding = 10.0 * np.finfo(float).eps
        previous_box = self._sampling_previous_box
        # Reuse requires one optimum for every coordinate bound, in unchanged envelope units.
        reuse = np.zeros(2 * active.size, dtype=bool)
        unit_points = np.empty((2 * active.size, active.size))
        if (
            active.size == self.bounds.dimension
            and previous_box is not None
            and previous_points is not None
        ):
            # Use the explicit program tolerance, rather than membership's rounding allowance.
            try:
                reuse = np.all(planar_deficits(new_cuts, previous_points, 0.0) <= 0.0, axis=1)
            except GeometryUnavailableError:
                # Normalized linear programs may remain representable when the raw
                # projection does not. The ordinary complete solve remains available.
                reuse[:] = False
            # The stored points replace these rows after the interpolation below. Growth moves a
            # stored point to the grown envelope face only up to rounding, so it can lie one
            # rounding step outside. The clip keeps these placeholder rows in [0, 1].
            unit_points[reuse] = np.clip(
                envelope.unit_coordinates(previous_points[reuse]), 0.0, 1.0
            )
        # SciPy loads at the first linear program, so importing designoptpy.sso stays light.
        from scipy.optimize import linprog

        solved = np.ones((2, self.bounds.dimension), dtype=bool)
        for column, axis in enumerate(active):
            objective = np.eye(active.size)[column]
            if not reuse[column]:
                low = linprog(
                    objective, A_ub=-matrix, b_ub=-thresholds, bounds=limits, method="highs"
                )
                if not low.success:
                    return envelope
                lower_unit[axis] = np.clip(low.fun - rounding, 0.0, 1.0)
                unit_points[column] = low.x
            else:
                solved[0, axis] = False
            if not reuse[active.size + column]:
                high = linprog(
                    -objective, A_ub=-matrix, b_ub=-thresholds, bounds=limits, method="highs"
                )
                if not high.success:
                    return envelope
                upper_unit[axis] = np.clip(-high.fun + rounding, 0.0, 1.0)
                unit_points[active.size + column] = high.x
            else:
                solved[1, axis] = False
        physical_limits = envelope.interpolate(np.vstack((lower_unit, upper_unit)))
        if previous_box is not None:
            physical_limits[~solved] = previous_box.as_array()[~solved]
        value = Box(physical_limits[0], physical_limits[1])
        object.__setattr__(self, "_sampling_cache", value)
        if active.size == self.bounds.dimension:
            optima = envelope.interpolate(unit_points)
            if previous_points is not None:
                optima[reuse] = previous_points[reuse]
            object.__setattr__(self, "_sampling_points", read_only_array(optima, dtype=np.float64))
        return value

    @property
    def membership_box(self) -> Box:
        """Return the box outside which the default :meth:`classify` accepts no point.

        No call-time inputs.

        Returns
        -------
        Box
            The envelope: ``sampling_bounds`` when set, else the tight box of the in-domain
            inside evidence, or ``bounds`` without a definition. The default classification,
            ``include_bounding_box=True``, requires every accepted point to lie in this box, so
            it contains the region.

        Raises
        ------
        ValueError
            The region has a definition but no envelope (see :attr:`sampling_box`).

        Notes
        -----
        The tighter :attr:`sampling_box` is not a membership box. The plane tolerance of
        :meth:`classify` can accept a point outside it, for example a point within rounding of
        an axis-aligned cut when ``tolerance`` is ``None``.
        """
        return self._envelope_box()

    @property
    def plot_envelope(self) -> Box:
        """Return the box that the candidate-space plotters cover with their grid.

        No call-time inputs.

        Returns
        -------
        Box
            :attr:`sampling_box`: the envelope tightened by the cuts. An uninitialized region,
            without definition and without ``sampling_bounds``, returns ``bounds``.

        Raises
        ------
        ValueError
            The region has a definition but no envelope (see :attr:`sampling_box`).

        Notes
        -----
        The region is the intersection of ``bounds``, its envelope, and its cuts, so the
        tightened envelope contains the region.
        """
        return self.sampling_box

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
        """Return the region volume: exact without cuts, otherwise a Monte Carlo estimate.

        No call-time inputs.

        Returns
        -------
        float | None
            The exact envelope measure of a region without cuts, such as a pending region
            (no definition, no cuts, and ``sampling_bounds`` set). It is zero for a flat box.
            The Monte Carlo estimate of :meth:`estimate_measure` for a region with cuts.
            ``None`` for an uninitialized region without ``sampling_bounds``.

        Notes
        -----
        A region without cuts classifies by its envelope box alone, so the box measure is its
        exact measure.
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
        """Return a Monte Carlo estimate with count, cache, and sampling uncertainty.

        Each read-only geometry owns its cache. Changing the requested sample
        count or seed refines independently without changing the scalar
        ``measure`` property's configured estimate. No caller random number generator (RNG) is
        consumed.

        The method samples the proposal box uniformly and scales its volume by the fraction
        inside the region. This is Monte Carlo estimation.
        Reusing an estimate for the same count and seed is memoization.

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
            Undefined geometry returns ``None`` values and zero work. A region without cuts
            returns its exact envelope measure without sampling: zero work,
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
        return _estimate_measure(
            self,
            number_samples,
            seed,
            confidence_level,
            refresh,
            evaluation_batch_size=evaluation_batch_size,
        )

    def classify(
        self,
        samples: ArrayLike,
        include_bounding_box: bool = True,
        *,
        distance_to_plane_tolerance: float | None = None,
    ) -> RegionClassification:
        """Classify sample rows against cuts and the optional envelope box.

        ``distance_to_plane_tolerance`` is a nonnegative additive tolerance in
        projected plane coordinates.  If omitted, the configured tolerance or
        a floating-point tolerance for each point-plane pair is used. The
        default uses product magnitudes from that pair. Domain widths and other
        query rows do not set its scale.

        Each cut compares a point's dot product with a plane threshold. Such an inequality defines a
        half-space; retained points satisfy every half-space.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.
        include_bounding_box : bool
            If true, the default membership, also restrict membership to the envelope:
            ``sampling_bounds``, else the tight box of the in-domain inside evidence. If false,
            apply only outer bounds and cuts, also for a pending region. Neither choice computes
            the cut-tightened :attr:`sampling_box`, so a query solves no linear programs.
        distance_to_plane_tolerance : float | None
            Nonnegative additive tolerance in projected plane coordinates.
            Its scale follows the stored cut direction; it need not be a
            physical distance.

        Returns
        -------
        RegionClassification
            Membership mask and one ranking score per row. Nonpositive scores
            identify accepted rows. The configured cut score is combined with
            the selected box score through a maximum.

        Notes
        -----
        Let ``d_j`` be the tolerance-adjusted deficit for cut j. With
        ``compute_variant_score=False``, the cut score is ``max(d_j)``.
        With true, ``variant_score_policy`` scores the deficit row. By default, an inside row
        scores the negative geometric mean of the margins ``-d_j``. An outside row scores the
        Euclidean norm of the positive ``d_j`` values. See
        :class:`designoptpy.core.evaluation.DeficitScoringPolicy`.
        Both modes require every cut deficit to be nonpositive. The selected
        box also constrains membership and the final score. Cut scaling and
        the box maximum mean scores need not be physical distances.

        The selected box is the stored or derived envelope, or ``bounds`` when
        ``include_bounding_box`` is false. It is not
        the cut-tightened :attr:`sampling_box`. That box uses the configured ``tolerance``, so
        it would reject points that a larger ``distance_to_plane_tolerance`` accepts. For
        example, with envelope ``[0, 1]``, the cut ``x >= 0.5``, and ``tolerance=0``, the
        query tolerance 0.1 accepts ``x = 0.45``, although ``sampling_box`` is ``[0.5, 1]``.

        :meth:`contains` returns the same labels without the scores, for a caller that reads
        only the membership mask.
        """
        points = _points(samples, self.bounds.dimension)
        include_bounding_box = _strict_logical(include_bounding_box, "include_bounding_box")
        tolerance = self._query_tolerance(distance_to_plane_tolerance)
        # A pending region, without evidence and cuts, is its envelope; false selects the domain.
        bounding_box = self._envelope_box() if include_bounding_box else self.bounds
        if not self.cuts:
            return RegionClassification(*bounding_box.classify(points))
        distances = stacked_planar_deficits(*self._cut_matrices(), points, tolerance)
        if self.compute_variant_score:
            policy = (
                DeficitScoringPolicy()
                if self.variant_score_policy is None
                else self.variant_score_policy
            )
            inside, score = policy.score(distances)
        else:
            score = np.max(distances, axis=1)
            inside = score <= 0
        bounds_inside, bounds_score = bounding_box.classify(points)
        inside &= bounds_inside
        score = np.maximum(score, bounds_score)
        return RegionClassification(inside, score)

    def contains(
        self,
        samples: ArrayLike,
        include_bounding_box: bool = True,
        *,
        distance_to_plane_tolerance: float | None = None,
    ) -> BoolArray:
        """Return the membership labels of :meth:`classify`, without the scores.

        Parameters
        ----------
        samples : array_like
            Finite values with samples on the first axis and one column per coordinate.
        include_bounding_box : bool
            If true, the default membership, also restrict membership to the envelope; if
            false, apply only outer bounds and cuts. The selected box is that of
            :meth:`classify`.
        distance_to_plane_tolerance : float | None
            Nonnegative additive tolerance in projected plane coordinates, as in
            :meth:`classify`. ``None`` uses the configured tolerance or the pairwise rounding
            allowance.

        Returns
        -------
        BoolArray, shape (n_samples,)
            True for a member row. The labels equal ``classify(samples, include_bounding_box,
            distance_to_plane_tolerance=...).is_inside`` for every row, also with
            ``compute_variant_score``.

        Raises
        ------
        ValueError
            The samples are not a finite matrix with one column per coordinate, the tolerance
            is negative or not finite, or the region has a definition but no envelope.
        GeometryUnavailableError
            The projection or its rounding allowance is not finite for a row inside the
            selected box and a cut up to the first removing cut of that row. Its status is
            ``arithmetic-unavailable``.

        Notes
        -----
        A row is a member when it lies in the selected box and every cut deficit of
        :func:`~designoptpy.sso.regions._planar_geometry.planar_deficits` is zero or negative.
        This is the label rule of :meth:`classify` for both scores. The method computes no
        score: no deficit maximum, no variant score, no box violation score, and no score
        combination.

        The method tests the cuts only on the rows inside the box. It then tests the cuts in
        stored order, in chunks, and each chunk tests only the rows that every earlier chunk
        kept. A row therefore leaves the test at the first chunk that holds a removing cut
        (an early stop). The first chunk holds 32 cuts, and each later chunk holds twice as
        many as the chunk before it. A chunk also holds at least 8,192 row-cut pairs, so a
        query with few rows tests many cuts in one chunk. An outside row often violates several
        cuts, so the small first chunks remove most outside rows at low cost. The doubling
        keeps the number of chunks small for the inside rows, which need every cut.
        Each deficit sums its coordinate terms in a fixed order, so it has the same bits in any
        chunk, and the labels equal those of :meth:`classify` bit for bit.

        A chunk test fails as a whole when one of its projections is not finite. That
        projection can belong to a cut after the first removing cut of a row, which the label
        does not need. The method then retests that chunk one cut at a time, and each cut tests
        only the rows that every earlier cut kept. So the early stop holds at the first
        removing cut of each row, and only a cut that some row still needs can raise.

        The label path raises only the errors of the label arithmetic that it needs. Errors
        that only the scores or the skipped pairs raise do not occur here: the score-range
        error of :meth:`~designoptpy.core.geometry.Box.classify` for a row far outside the box,
        the errors of ``variant_score_policy``, and a projection that is not finite for a row
        outside the box or for a cut after the first removing cut of a row. Such a row is
        labeled outside.
        """
        points = _points(samples, self.bounds.dimension)
        include_bounding_box = _strict_logical(include_bounding_box, "include_bounding_box")
        tolerance = self._query_tolerance(distance_to_plane_tolerance)
        bounding_box = self._envelope_box() if include_bounding_box else self.bounds
        inside = bounding_box.contains(points)
        if not self.cuts:
            return inside
        anchors, directions = self._cut_matrices()
        remaining = np.flatnonzero(inside)
        start, width = 0, _FIRST_LABEL_CHUNK_CUTS
        while remaining.size and start < anchors.shape[0]:
            stop = min(start + max(width, _LABEL_CHUNK_PAIRS // remaining.size), anchors.shape[0])
            try:
                deficits = stacked_planar_deficits(
                    anchors[start:stop], directions[start:stop], points[remaining], tolerance
                )
                # A row stays a candidate only when no cut of this chunk removes it.
                remaining = remaining[np.all(deficits <= 0.0, axis=1)]
            except GeometryUnavailableError:
                # The failed projection can belong to a cut after the first removing cut of
                # a row. Retest the chunk one cut at a time, so only a needed cut can raise.
                for cut in range(start, stop):
                    if not remaining.size:
                        break
                    deficits = stacked_planar_deficits(
                        anchors[cut : cut + 1],
                        directions[cut : cut + 1],
                        points[remaining],
                        tolerance,
                    )
                    remaining = remaining[deficits[:, 0] <= 0.0]
            start, width = stop, 2 * width
        inside[:] = False
        inside[remaining] = True
        return inside

    def _query_tolerance(self, distance_to_plane_tolerance: float | None) -> float | None:
        """Return the membership tolerance of one query.

        Parameters
        ----------
        distance_to_plane_tolerance : float | None
            Query tolerance of :meth:`classify` or :meth:`contains`, or ``None``.

        Returns
        -------
        float | None
            The finite nonnegative query tolerance, else the configured :attr:`tolerance`.
            ``None`` selects the pairwise rounding allowance.

        Raises
        ------
        ValueError
            The query tolerance is negative or not finite.
        """
        if distance_to_plane_tolerance is None:
            return self.tolerance
        tolerance = float(distance_to_plane_tolerance)
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("distance_to_plane_tolerance must be finite and nonnegative")
        return tolerance

    def _cut_matrices(self) -> tuple[FloatArray, FloatArray]:
        """Return the stacked anchors and directions of the cuts, cached.

        No call-time inputs. The region has at least one cut.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Read-only anchors and directions, each of shape ``(n_cuts, dimension)``.

        Notes
        -----
        The region is immutable, so its cut matrices are stacked once, at the first query.
        """
        stacked = self._cut_arrays
        if stacked is None:
            stacked = (
                np.stack([cut.anchor for cut in self.cuts]),
                np.stack([cut.direction for cut in self.cuts]),
            )
            stacked[0].setflags(write=False)
            stacked[1].setflags(write=False)
            object.__setattr__(self, "_cut_arrays", stacked)
        return stacked

    def generated(
        self,
        samples: ArrayLike,
        trimming_information: Sequence[PlanarCut] | None = None,
        *,
        envelope: Box | None = None,
    ) -> PlanarRegion:
        """Replace cuts, envelope, and definition evidence in a new read-only region.

        Prior cuts and evidence are discarded. Every row is labeled by the default membership:
        the domain, the envelope, and the cuts. ``shape_definition`` selects the shape evidence;
        redundancy-check cadence restarts.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.
        trimming_information : Sequence[PlanarCut] | None
            Planar cuts for the new region. ``None`` applies no cuts.
        envelope : Box | None, default=None
            Explicit envelope inside ``bounds``, stored as ``sampling_bounds``. ``None`` derives
            the envelope from the tight box of the in-domain rows that satisfy every cut.

        Returns
        -------
        PlanarRegion
            New region generated from the supplied samples and trimming cuts.

        Raises
        ------
        ValueError
            ``envelope`` is ``None`` and no row lies in the domain and on the retained side of
            every cut. Negative evidence alone cannot define a region, so the domain is not
            used as a substitute envelope.
        """
        points = _points(samples, self.bounds.dimension)
        cuts = () if trimming_information is None else tuple(trimming_information)
        return _with_geometric_labels(
            self, points, cuts, envelope, 0, shape_definition=self.shape_definition
        )

    def update_candidate_space(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike | None = None,
        trimming_information: Sequence[PlanarCut] | None = None,
    ) -> PlanarRegion:
        """Return a new read-only region with updated samples and cuts.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.
        is_inside : array_like or None
            Planar geometry determines labels from cuts; supplied labels do
            not replace geometric membership.
        trimming_information : Sequence[PlanarCut] | None
            Additional planar cuts. ``None`` adds no cuts.

        Returns
        -------
        PlanarRegion
            New read-only region containing the supplied cuts and sample evidence.
        """

        points = _points(samples, self.bounds.dimension)
        if is_inside is not None:
            _binary_labels(is_inside, points.shape[0])
        supplied = () if trimming_information is None else tuple(trimming_information)
        definition = RegionDefinition(points, np.ones(points.shape[0], dtype=bool))
        return self.updated(supplied, definition)

    def updated(
        self,
        cuts: Sequence[PlanarCut],
        definition: RegionDefinition | None = None,
        *,
        prune_redundant: bool = True,
        redundancy_margin: float = 1e-6,
        detailed_redundancy: bool = True,
    ) -> PlanarRegion:
        """Return a planar region with new cuts and refreshed evidence.

        The returned envelope is the envelope of this region, :attr:`membership_box`. The
        :attr:`sampling_box` of the result
        is recomputed from this envelope and the combined cuts. Under the default ``"exact"``
        ``redundancy_rule`` an update therefore never enlarges the region, whatever new rows it
        receives. The opt-in ``"witness"`` rule can remove older cuts that still bound the
        region, and the region then grows within this envelope. In both cases membership never
        depends on the linear-program rounding of a tightened box. A pending region
        (initialized from a box, without evidence) follows the same rule with its box as the
        envelope. An
        uninitialized region, without ``sampling_bounds``, has no envelope: it is generated from
        the new evidence, as :meth:`generated` without ``envelope`` does.

        Parameters
        ----------
        cuts : Sequence[PlanarCut]
            Additional planar cuts in input order.
        definition : RegionDefinition | None
            Evidence associated with the new cuts; ``None`` supplies no new points.
        prune_redundant : bool
            Whether to discard cuts made redundant by the combined geometry.
        redundancy_margin : float, default=1e-6
            Margin of the detailed check in unit-box projection coordinates (see
            :func:`prune_planar_cuts`). Under the default ``"exact"`` ``redundancy_rule``, a
            cut is removed only when the other cuts imply it with at least this margin. Under
            ``"witness"``, a projected row is a witness only when its projection lies below the
            threshold of the cut plus this margin (see :func:`prune_planar_cuts_by_witness`).
        detailed_redundancy : bool
            Whether cadence-triggered pruning may run the detailed check. The check runs only
            when ``cuts`` is not empty.

        Returns
        -------
        PlanarRegion
            Read-only region containing the retained cuts and merged evidence.

        Raises
        ------
        ValueError
            The region is uninitialized and no new row lies in the domain and on the retained
            side of every cut, so no envelope exists (see :meth:`generated`). Also raised when
            the detailed check runs with at least two cuts after the equal-normal rule and
            ``redundancy_margin`` is negative or not finite.

        Notes
        -----
        Pruning runs only when the combined cuts number at least two. Cheap pruning keeps the
        strictest of the cuts whose unit normals are exactly equal. An update counts toward
        the cadence only when it adds cuts and at least two cuts exist before cheap pruning.
        Cadence and ``perform_detailed_redundancy_check`` control the detailed
        opportunity. Under the default ``"exact"`` ``redundancy_rule``, that separate pass uses
        bounded half-space linear programs with ``redundancy_margin``. Under ``"witness"``, it
        projects the witness rows of ``witness_source`` onto each plane, solves no linear
        program, and removes without proof each older cut without a witness; a cut counts as
        new when it equals a cut of ``cuts``. Such a removal also discards the stored
        coordinate-bound optima, because the region can grow. The pass runs only for an update
        that adds cuts, because only new cuts
        can make earlier cuts redundant at an update. An evidence refresh without
        cuts, such as the one that component trimming makes before ranking, therefore keeps
        every cut that the equal-normal check keeps.
        Finite sample evidence does not certify a cut as redundant.
        The detailed check reuses the non-redundancy witnesses of this region (see the class
        notes). A new cut therefore usually costs one or a few linear programs instead of one
        per cut.
        The merged evidence keeps only the coordinate extrema of the earlier evidence (see
        :func:`_extreme_evidence`). It then adds the new samples and the anchors of the cuts
        that remain after pruning. A pending region has no earlier evidence.
        Every evidence row gets the label of the default membership of the result, so a row
        outside the kept envelope is labeled outside. The labels read only the envelope and the
        cuts. The tightened :attr:`sampling_box` costs up to ``2 * dimension`` bounded
        linear programs at its first use when the cuts are not axis-aligned. Stored optima
        that remain feasible keep their exact prior bounds and need no new solve. With
        ``extended_update_proof_reuse``, the anchor of each new cut is its witness candidate,
        and stored optima also pass through an update whose source never computed its box.
        """
        combined = self.cuts + tuple(cuts)
        # An anchor lies on its own plane, and a trimming anchor lies between two current
        # members, so it often satisfies every other cut. With extended_update_proof_reuse it is
        # the witness candidate of its new cut; the detailed check tests it before it keeps the
        # cut.
        new_witnesses: tuple[FloatArray | None, ...] = (
            tuple(cut.anchor for cut in cuts)
            if self.extended_update_proof_reuse
            else (None,) * len(cuts)
        )
        witnesses = (self._redundancy_witnesses or (None,) * len(self.cuts)) + new_witnesses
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
        # True when the witness rule removed a cut without proof, so the region can grow.
        witness_removed = False
        # A single cut has no other cut to imply it, so the update neither prunes nor counts it.
        should_prune = (
            prune_redundant and self.check_redundant_trimming_update and len(combined) > 1
        )
        if should_prune:
            # Only new cuts can make earlier cuts redundant at an update.
            check_count += int(bool(cuts))
            opportunity = bool(cuts) and check_count >= self.check_redundancy_cadence
            if opportunity:
                check_count = 0
            detailed = (
                opportunity and detailed_redundancy and self.perform_detailed_redundancy_check
            )
            if detailed and self.redundancy_rule == "witness":
                # The witness rule tests the cuts that the equal-normal rule keeps, and its
                # rows hold the anchors of these cuts. It needs two cuts, as the proof does, so
                # an invalid margin raises its error only when two cuts survive that rule.
                combined, witnesses = prune_planar_cuts(
                    combined, self.bounds, detailed=False, witnesses=witnesses
                )
                if len(combined) > 1:
                    kept_before = len(combined)
                    combined, witnesses = prune_planar_cuts_by_witness(
                        combined,
                        self.bounds,
                        self._witness_rows(new_points, combined),
                        # A cut of this update is never removed by the witness rule.
                        tuple(cut in cuts for cut in combined),
                        redundancy_margin=redundancy_margin,
                        witnesses=witnesses,
                    )
                    witness_removed = len(combined) < kept_before
            else:
                if detailed and not (np.isfinite(redundancy_margin) and redundancy_margin >= 0):
                    # Only the proof reads the margin, and the proof needs two cuts after the
                    # equal-normal rule. An invalid margin therefore raises its error only when
                    # two cuts survive that rule.
                    combined, witnesses = prune_planar_cuts(
                        combined, self.bounds, detailed=False, witnesses=witnesses
                    )
                    detailed = len(combined) > 1
                # One call applies the equal-normal rule and, when the check runs, the detailed
                # proof. The proof needs at least two cuts after the equal-normal rule. The
                # margin matters only for the proof; zero is a valid placeholder otherwise.
                combined, witnesses = prune_planar_cuts(
                    combined,
                    self.bounds,
                    redundancy_margin=redundancy_margin if detailed else 0.0,
                    detailed=detailed,
                    witnesses=witnesses,
                )
        # The evidence holds the anchors of the retained cuts only.
        evidence = np.vstack((earlier, new_points, *(cut.anchor[None, :] for cut in combined)))
        if self.check_duplicate_points_update:
            evidence = np.unique(evidence, axis=0)
        # The result keeps the envelope of this region. Its sampling_box is recomputed from
        # this envelope and the combined cuts.
        region = _with_geometric_labels(
            self,
            evidence,
            combined,
            self.membership_box,
            check_count,
            shape_definition=self.shape_definition,
        )
        object.__setattr__(region, "_redundancy_witnesses", witnesses)
        # A feasible old optimum still attains its old bound in the smaller region.
        # Removing a cut with a positive tolerance can enlarge the accepted set, so that case
        # starts without prior bounds. Without new cuts the geometry is unchanged. A removal
        # by the witness rule has no proof and can enlarge the nominal region, so it also
        # starts without prior bounds.
        removed_cut = len(combined) < len(self.cuts) + len(cuts)
        can_reuse_bounds = not (
            (removed_cut and self.tolerance is not None and self.tolerance > 0) or witness_removed
        )
        if can_reuse_bounds and self._sampling_cache is not None:
            if not cuts:
                object.__setattr__(region, "_sampling_cache", self._sampling_cache)
            else:
                object.__setattr__(region, "_sampling_previous_box", self._sampling_cache)
                object.__setattr__(region, "_sampling_new_cuts", tuple(cuts))
            object.__setattr__(region, "_sampling_points", self._sampling_points)
        elif (
            can_reuse_bounds
            and self.extended_update_proof_reuse
            and self._sampling_previous_box is not None
            and self._sampling_points is not None
        ):
            # This region never computed its box, but it still holds the optima of an earlier
            # box. They stay valid for the smaller region when they satisfy every cut added
            # since their solve, so the result tests them against all those cuts.
            object.__setattr__(region, "_sampling_previous_box", self._sampling_previous_box)
            object.__setattr__(region, "_sampling_new_cuts", self._sampling_new_cuts + tuple(cuts))
            object.__setattr__(region, "_sampling_points", self._sampling_points)
        return region

    def _witness_rows(self, new_points: FloatArray, cuts: Sequence[PlanarCut]) -> FloatArray:
        """Return the rows that the witness rule projects, as ``witness_source`` selects them.

        Parameters
        ----------
        new_points : FloatArray, shape (n_new, dimension)
            Rows of the current update.
        cuts : sequence of PlanarCut
            Nonempty cuts that remain after the equal-normal rule, in cut order.

        Returns
        -------
        FloatArray, shape (n_rows, dimension)
            For ``"anchors"``, the anchors of ``cuts``. For ``"evidence"``, every row of the
            stored definition of this region (none for a pending region), then
            ``new_points``, then the anchors. No row is removed as a duplicate.
        """
        anchors = np.stack([cut.anchor for cut in cuts])
        if self.witness_source == "anchors":
            return anchors
        prior = (
            np.empty((0, self.bounds.dimension), dtype=float)
            if self.definition is None
            else self.definition.samples
        )
        return np.vstack((prior, new_points, anchors))

    def initialize_from_box(self, initial_box: Box) -> PlanarRegion:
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
        PlanarRegion
            Pending region with the envelope, retaining all object options.
        """
        _validate_contained_box(self.bounds, initial_box, "initial_box")
        return replace(
            self, cuts=(), definition=None, sampling_bounds=initial_box, redundancy_check_count=0
        )

    @property
    def exact_proposal_masks(self) -> bool:
        """Return true: applying a planar proposal removes the rows of its mask.

        No call-time inputs.

        A planar trial adds one half-space to the current cuts. Current members already pass
        the earlier cuts, and the mask marks the rows on the removed side of the new plane.
        :meth:`propose_trimming` computes each mask with :func:`planar_deficits` and this
        region's ``tolerance``, the same test that membership applies to the new cut. The
        proposals use only the samples and the trimming options, not the cuts. Component
        trimming therefore ranks planar proposals on their masks and applies the accepted cuts
        of the selected pass in one update. The applied region keeps the envelope of the
        current region, and the default ``"exact"`` redundancy pruning removes only cuts that
        the other cuts imply. The opt-in ``"witness"`` rule can also remove older cuts without
        proof, but it never removes a cut of the update. A current member satisfies every older
        cut, so the removal of an older cut can re-admit only rows that are not current
        members. In both cases a current member therefore leaves the applied region exactly
        when a mask entry of an accepted cut is true. A difference raises an error in component
        trimming.

        Returns
        -------
        bool
            Always True. A proposed half-space uses the same deficit and tolerance
            test as region membership, so its mask identifies exactly the removed rows.
        """
        return True

    def propose_trimming(
        self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
    ) -> tuple[BoolArray, tuple[object, ...]]:
        """Propose removals using this region's validated trimming options.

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
            Removal-mask columns and corresponding geometry description. Each mask replays the
            region's membership test of its cut with this region's ``tolerance``.
        """
        # The region validated its options record at construction, so the proposal uses it
        # directly. The rows come from the caller and are checked on every call.
        points, keep = _proposal_inputs(samples, remove_index, is_keep)
        return _planar_trimming_candidates(
            points, remove_index, keep, self.trimming_options, self.tolerance
        )

    def apply_trimming(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike,
        information: Sequence[object],
        *,
        trial: bool = False,
    ) -> PlanarRegion:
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
            If true, skip the detailed redundancy linear programs (see :meth:`updated`).
            Component trimming uses such a temporary copy only to read a measure. It applies
            all accepted cuts of the selected pass in one update with ``trial=False``.

        Returns
        -------
        PlanarRegion
            Updated region with the same validated configuration.

        Notes
        -----
        Selected half-spaces intersect the existing region. Membership is recomputed from geometry,
        because finite row labels cannot define membership between samples.
        A trial copy can keep cuts that the detailed check would remove as redundant by at least
        its margin of 1e-6. Such a cut excludes no point, so the trial and the checked region
        have the same membership and rank the proposal alike.
        """
        if not all(isinstance(item, PlanarCut) for item in information):
            raise TypeError("information must contain PlanarCut payloads")
        cuts = tuple(item for item in information if isinstance(item, PlanarCut))
        # The same steps as update_candidate_space, with the trial choice passed to updated.
        points = _points(samples, self.bounds.dimension)
        if is_inside is not None:
            _binary_labels(is_inside, points.shape[0])
        definition = RegionDefinition(points, np.ones(points.shape[0], dtype=bool))
        return self.updated(cuts, definition, detailed_redundancy=not trial)

    def expanded(self, growth_rate: float) -> PlanarRegion:
        """Move the envelope, cuts, and evidence outward within the read-only design bounds.

        Parameters
        ----------
        growth_rate : float
            Nonnegative step in unit-domain coordinates, that is, as a fraction of the
            design-domain widths.

        Returns
        -------
        PlanarRegion
            New read-only region expanded within its design bounds.

        Raises
        ------
        ValueError
            ``growth_rate`` is negative or not finite.
        GeometryUnavailableError
            An anchor coordinate is outside the floating-point range in unit coordinates.

        Notes
        -----
        Every face of the region moves outward by ``growth_rate`` in unit-domain coordinates:

        - The envelope grows by :func:`~designoptpy.core.geometry.grow_box` from the tightened
          :attr:`sampling_box`: each face moves by ``growth_rate`` times the domain width and
          is clipped to the domain, as a box region grows.
        - With ``plane-direction``, each anchor moves along the outward unit normal of its
          plane in unit-domain coordinates. A cut ``x @ w >= a @ w`` has the unit-domain normal
          ``m = w * widths``, so the anchor moves along ``-m / |m|``. The plane offset, measured
          in unit-domain coordinates, then moves by exactly ``growth_rate`` before clipping to
          the domain, for every cut normalization. ``away-from-center`` instead moves each anchor
          away from the inside centroid. Both keep each cut normal unchanged.
        - Each evidence row in the domain moves away from the inside centroid, or from the
          domain center without inside evidence. Its step stops at the first domain face along
          its ray, so the moved row stays on that ray. Rows outside the domain are negative
          observations; they stay unchanged and are not moved into the domain.

        A moved cut that retains the whole domain is dropped. With
        ``check_redundant_trimming_growth``, cuts with exactly equal unit normals then keep only
        the strictest one. Growth runs no detailed linear-program check. With
        ``move_witnesses_on_growth``, the default, each non-redundancy witness moves by the
        unit-domain displacement of its anchor and stays aligned with the retained cuts (see
        :meth:`_moved_witnesses`). Without it, the grown region keeps no witness.

        With ``plane-direction``, retained anchors that need no domain clipping move every
        plane outward by the full step. Moving each old coordinate-bound optimum along its
        coordinate axis by that step remains inside all moved planes, since every unit-normal
        entry lies in [-1, 1]. These points reach the grown-envelope faces. The grown
        envelope is therefore already the tightened box, up to its earlier rounding allowance.
        Stored optima then avoid all linear programs. Clipped anchors or missing optima use the
        ordinary sampling-box calculation.

        The grown evidence keeps every earlier row, the moved copies of the in-domain rows, and
        the anchors of the grown cuts. Every row gets the label of the default membership of the
        grown region. A pending region without evidence and cuts grows only its envelope. A
        region with cuts and without evidence moves its cuts with the domain center as the
        growth center, because a grown region must relax its cuts. Its anchors become its
        evidence. An uninitialized region, without evidence, cuts, and ``sampling_bounds``, is
        the whole domain and is returned unchanged, so its measure stays unavailable.
        """
        if not np.isfinite(growth_rate) or growth_rate < 0:
            raise ValueError("growth_rate must be nonnegative and finite")
        if growth_rate == 0 or (
            self.definition is None and self.sampling_bounds is None and not self.cuts
        ):
            # An uninitialized region is the whole domain, which cannot grow.
            return self
        grown_envelope = grow_box(self.sampling_box, self.bounds, growth_rate)
        if self.definition is None and not self.cuts:
            # A pending box seed, also a point seed, grows its faces like a box region.
            return replace(self, sampling_bounds=grown_envelope)
        active = self.active_design
        center_unit = (
            np.mean(self.bounds.unit_coordinates(active), axis=0)
            if active.shape[0]
            else np.full(self.bounds.dimension, 0.5)
        )
        center = self.bounds.interpolate(center_unit[None, :])[0]
        # Every cut moves first. The deletion test below reads the moved cut, because an
        # away-from-center move can bring a cut back inside the domain.
        retained = self.cuts
        anchor_points = (
            np.vstack([cut.anchor for cut in retained])
            if retained
            else np.empty((0, self.bounds.dimension))
        )
        anchor_unit = self.bounds.unit_coordinates(anchor_points)
        if np.any(~np.isfinite(anchor_unit)):
            raise GeometryUnavailableError(
                "planar growth coordinates are unavailable", status="arithmetic-unavailable"
            )
        directions = (
            np.vstack([cut.direction for cut in retained])
            if retained
            else np.empty((0, self.bounds.dimension))
        )
        if self.growth_direction_type == "plane-direction":
            # The plane normal in unit-domain coordinates is direction * widths.
            anchor_direction = unit_directions(-(directions * self.bounds.lengths))
        elif self.normalize_growth_direction:
            anchor_direction = unit_directions(anchor_unit - center_unit)
        else:
            anchor_direction = unit_directions(anchor_points - center)
        moved_anchor_unit = anchor_unit + growth_rate * anchor_direction
        clipped_anchor_unit = np.clip(moved_anchor_unit, 0.0, 1.0)
        clipped_anchor = np.any(moved_anchor_unit != clipped_anchor_unit, axis=1)
        moved_anchors = read_only_array(
            self.bounds.interpolate(clipped_anchor_unit), dtype=np.float64
        )
        keep_cut = cuts_restrict_box(moved_anchors, directions, self.bounds)
        # Only the anchor moves. Each moved cut keeps the checked normal, normalization, and
        # direction of its source cut, and interpolation gives a finite anchor in the domain.
        grown = tuple(
            PlanarCut._from_checked(anchor, cut.inward_normal, cut.normalization, cut.direction)
            for anchor, cut, keep in zip(moved_anchors, retained, keep_cut, strict=True)
            if keep
        )
        full_plane_growth = self.growth_direction_type == "plane-direction" and not np.any(
            clipped_anchor[keep_cut]
        )
        # Each witness moves by the displacement of its anchor; the next detailed check tests
        # every moved point again before it keeps a cut. Without the option, the moved cuts
        # start without witnesses.
        witnesses: tuple[FloatArray | None, ...] = ()
        if self.move_witnesses_on_growth and self._redundancy_witnesses:
            witnesses = tuple(
                witness
                for witness, keep in zip(
                    self._moved_witnesses(clipped_anchor_unit - anchor_unit), keep_cut, strict=True
                )
                if keep
            )
        check_count = self.redundancy_check_count
        if self.check_redundant_trimming_growth and len(grown) > 1:
            # Growth applies only the exact equal-normal rule. The detailed proof and its
            # cadence wait for an update that adds cuts.
            grown, witnesses = prune_planar_cuts(
                grown, self.bounds, detailed=False, witnesses=witnesses or None
            )
        earlier = (
            np.empty((0, self.bounds.dimension), dtype=float)
            if self.definition is None
            else self.definition.samples
        )
        if not earlier.shape[0] and not grown:
            # Every cut of a region without evidence now retains the domain.
            return replace(self, cuts=(), sampling_bounds=grown_envelope)
        # Only rows in the domain start a bounded domain ray; outside rows stay unchanged.
        movable = earlier[self.bounds.contains(earlier)]
        sample_unit = self.bounds.unit_coordinates(movable)
        unit = (
            unit_directions(sample_unit - center_unit)
            if self.normalize_growth_direction
            else unit_directions(movable - center)
        )
        steps = face_limited_steps(sample_unit, unit, growth_rate)
        moved = self.bounds.interpolate(np.clip(sample_unit + steps[:, None] * unit, 0.0, 1.0))
        evidence = np.vstack(
            (
                earlier,
                moved,
                *(cut.anchor[None, :] for cut in grown),
            )
        )
        if self.check_duplicate_points_growth:
            evidence = np.unique(evidence, axis=0)
        region = _with_geometric_labels(
            self,
            evidence,
            grown,
            grown_envelope,
            check_count,
            shape_definition=self.shape_definition,
        )
        object.__setattr__(region, "_redundancy_witnesses", witnesses)
        if full_plane_growth and self._sampling_points is not None:
            # Moving an old coordinate optimum along its axis by at most growth_rate remains
            # inside every plane moved by growth_rate: a unit normal has no entry below -1.
            # The point reaches the corresponding grown-envelope face, up to old rounding.
            dimension = self.bounds.dimension
            optima = self._sampling_points.copy()
            axes = np.arange(dimension)
            shift = growth_rate * self.bounds.lengths
            optima[axes, axes] = np.maximum(optima[axes, axes] - shift, self.bounds.lower)
            optima[dimension + axes, axes] = np.minimum(
                optima[dimension + axes, axes] + shift, self.bounds.upper
            )
            object.__setattr__(region, "_sampling_cache", grown_envelope)
            object.__setattr__(
                region, "_sampling_points", read_only_array(optima, dtype=np.float64)
            )
        return region

    def _moved_witnesses(self, displacement: FloatArray) -> tuple[FloatArray | None, ...]:
        """Return the stored non-redundancy witnesses moved with the anchors of their cuts.

        Parameters
        ----------
        displacement : FloatArray, shape (n_cuts, dimension)
            Unit-domain displacement of each anchor of this region during growth, after the
            anchor was clipped to the domain.

        Returns
        -------
        tuple of FloatArray or None
            One entry per cut of this region. A witness moves by the displacement of its
            anchor in unit-domain coordinates and is clipped to the domain; the result is a
            read-only design point. None stays None.

        Notes
        -----
        Plane-direction growth moves each plane outward by ``growth_rate`` along its unit
        normal ``n_i`` in unit-domain coordinates. A witness that moves with its anchor keeps
        its projection relative to its own plane. Its slack to another plane ``j`` grows by
        ``growth_rate * (1 - n_j @ n_i)``, which is not negative for unit normals. So a moved
        witness stays a witness when no anchor is clipped. A clipped anchor, a clipped
        witness, or away-from-center growth can break this property. The next detailed check
        tests every point again (see :func:`prune_planar_cuts`), so a point that fails costs
        only the linear program that the cut would need without it.
        """
        present = [witness is not None for witness in self._redundancy_witnesses]
        if not any(present):
            return tuple(None for _ in present)
        stacked = np.vstack(
            [witness for witness in self._redundancy_witnesses if witness is not None]
        )
        shift = displacement[np.asarray(present, dtype=bool)]
        unit = np.clip(self.bounds.unit_coordinates(stacked) + shift, 0.0, 1.0)
        points = self.bounds.interpolate(unit)
        points.setflags(write=False)
        moved = iter(points)
        return tuple(next(moved) if has_witness else None for has_witness in present)

    def convex_hull(
        self,
        tolerance: float = 1e-9,
        fixed_variables: ArrayLike | None = None,
        *,
        maximum_candidates: int | None = 1_000_000,
    ) -> tuple[FloatArray, IntArray, float | None]:
        """Reconstruct the clipped convex region, optionally at a fixed slice.

        Parameters
        ----------
        tolerance : float
            Nonnegative dimensionless plane tolerance after unit-box normalization.
            Box boundaries use a separate machine-precision tolerance.
        fixed_variables : array_like or None
            One value per coordinate. NaN selects a free coordinate. Returned
            vertices contain only free coordinates.
        maximum_candidates : int | None, default=1_000_000
            Limit on plane intersections examined; ``None`` disables the guard. The default
            equals the default ``GeometryWorkPolicy.maximum_combinations``.

        Returns
        -------
        tuple[FloatArray, IntArray, float | None]
            Free-coordinate vertices, facet indices, and measure in that
            free-coordinate space. An empty region has empty arrays and zero
            measure. A nonempty slice with fewer dimensions also has zero
            measure. A pending region (initialized from a box, without evidence)
            reconstructs its envelope box. An
            uninitialized region, without ``sampling_bounds``, has ``None`` measure.
            Candidate-budget or arithmetic limits raise :class:`GeometryUnavailableError`;
            :meth:`convex_hull_evidence` reports limits without discarding the
            candidate. The arrays are read-only and can be shared with later calls.

        Notes
        -----
        Reconstruction uses unit-box coordinates. Let d count free coordinates
        with nonzero proposal width. At a bounded-polytope vertex, d independent
        boundary equations fix those coordinates. The method enumerates d-plane combinations,
        skips rank-deficient systems, and retains intersections satisfying every
        half-space and box bound. With m remaining planes, this can require
        ``m choose d`` intersections. ``maximum_candidates`` bounds that work.
        Cuts satisfied throughout the proposal box are removed before counting.
        Physical units therefore do not determine rank or feasibility.

        Measure uses all returned free coordinates, not the slice's intrinsic
        dimension. A line with two free coordinates has zero area. Fixing one
        coordinate can instead return its length in one free coordinate.
        A feasible fully fixed slice returns one point with zero coordinates
        and measure one, the zero-dimensional counting convention. An infeasible
        fixed slice remains empty with measure zero.

        The region is immutable, so it keeps its last completed reconstruction, keyed by
        ``tolerance`` and the bytes of the fixed values. A repeated call, such as the next
        geometry comparison of the same region, returns it without a new enumeration. Every
        call still validates its arguments, and a cap below the stored plane-choice count
        still raises the ``work-limit`` error. A limit that stopped a reconstruction is not
        kept, so the next call tries again.
        """

        # A pending region is its envelope box; only an uninitialized region has none.
        envelope = self.sampling_bounds
        if envelope is None and self.definition is not None:
            envelope = self._envelope_box()
        if envelope is None:
            return (
                np.empty((0, self.bounds.dimension), dtype=float),
                np.empty((0, self.bounds.dimension), dtype=int),
                None,
            )
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        if maximum_candidates is not None:
            maximum_candidates = validate_integer(
                maximum_candidates, "maximum_candidates", minimum=1
            )
        fixed = (
            np.full(self.bounds.dimension, np.nan)
            if fixed_variables is None
            else np.asarray(fixed_variables, dtype=float).reshape(-1)
        )
        if fixed.shape != (self.bounds.dimension,):
            raise ValueError("fixed_variables must contain one value per design variable")
        fixed_mask = ~np.isnan(fixed)
        if np.any(fixed[fixed_mask] < self.bounds.lower[fixed_mask]) or np.any(
            fixed[fixed_mask] > self.bounds.upper[fixed_mask]
        ):
            raise ValueError("fixed variables must lie inside candidate-region bounds")
        # Validation runs on every call; only the reconstruction is reused. A smaller cap than
        # the stored plane-choice count still reports the work limit.
        key = (float(tolerance), fixed.tobytes())
        cached = self._hull_cache
        if cached is None or cached[0] != key:
            candidates, (vertices, facets, measure) = self._reconstructed_hull(
                envelope, float(tolerance), fixed, maximum_candidates
            )
            vertices.setflags(write=False)
            facets.setflags(write=False)
            cached = (key, candidates, (vertices, facets, measure))
            object.__setattr__(self, "_hull_cache", cached)
        _, candidates, result = cached
        if maximum_candidates is not None and candidates > maximum_candidates:
            raise GeometryUnavailableError(
                "convex hull exceeds maximum_candidates", status="work-limit"
            )
        return result

    def _reconstructed_hull(
        self,
        envelope: Box,
        tolerance: float,
        fixed: FloatArray,
        maximum_candidates: int | None,
    ) -> tuple[int, tuple[FloatArray, IntArray, float]]:
        """Enumerate the vertices of :meth:`convex_hull` for checked inputs.

        Parameters
        ----------
        envelope : Box
            Envelope of this region; it defines the unit coordinates.
        tolerance : float
            Checked nonnegative plane tolerance after unit-box normalization.
        fixed : FloatArray, shape (dimension,)
            Checked fixed values inside the bounds; NaN marks a free coordinate.
        maximum_candidates : int or None
            Checked cap on the plane choices; ``None`` sets no cap.

        Returns
        -------
        candidates : int
            Number of plane choices that the cap is compared with; zero when the result needs
            no enumeration.
        result : tuple of FloatArray, IntArray, and float
            Free-coordinate vertices, facet indices, and measure, as :meth:`convex_hull`
            describes them.

        Raises
        ------
        GeometryUnavailableError
            The plane choices exceed ``maximum_candidates`` (status ``work-limit``), or the
            intersection or hull arithmetic is unavailable (status ``arithmetic-unavailable``).
        """
        fixed_mask = ~np.isnan(fixed)
        free = np.flatnonzero(~fixed_mask)
        effective_bounds = envelope
        empty_points = np.empty((0, free.size), dtype=float)
        empty_facets = np.empty((0, free.size), dtype=int)
        if np.any(fixed[fixed_mask] < effective_bounds.lower[fixed_mask]) or np.any(
            fixed[fixed_mask] > effective_bounds.upper[fixed_mask]
        ):
            return 0, (empty_points, empty_facets, 0.0)
        origin = effective_bounds.lower.copy()
        origin[fixed_mask] = fixed[fixed_mask]
        active = np.flatnonzero(~fixed_mask & (effective_bounds.lower < effective_bounds.upper))
        reduced, values, empty = normalized_halfspaces(
            self.cuts, effective_bounds, origin, active, tolerance, self.bounds
        )
        if empty:
            return 0, (empty_points, empty_facets, 0.0)
        if active.size == 0:
            return 0, (origin[free][None, :], empty_facets, 1.0 if free.size == 0 else 0.0)
        number_planes = reduced.shape[0]
        matrix = np.vstack((reduced, np.eye(active.size), -np.eye(active.size)))
        rhs = np.r_[values, np.zeros(active.size), -np.ones(active.size)]
        vertices: list[FloatArray] = []
        candidates = comb(matrix.shape[0], active.size)
        if maximum_candidates is not None and candidates > maximum_candidates:
            raise GeometryUnavailableError(
                "convex hull exceeds maximum_candidates", status="work-limit"
            )
        # A vertex on a box face can round just outside [0, 1]; this allowance keeps it.
        bound_tolerance = 10.0 * np.finfo(float).eps
        # Rows that are exactly equal or exactly opposite share a group, for example the two
        # faces of one coordinate. A choice with two rows of one group is exactly singular and
        # fixes no vertex, so it is dropped before the gather and the factorizations.
        groups = _exact_dependence_groups(matrix)
        selections = combinations(range(matrix.shape[0]), active.size)
        # Process plane choices in bounded batches. A determinant sign excludes the other
        # exactly singular systems before the stacked solve. Only feasible intersections need
        # the more expensive numerical-rank check; infeasible ones cannot become vertices.
        # The batch length bounds the temporary memory to 4096 * d * d values.
        for _ in range(0, candidates, 4096):
            selected = np.fromiter(
                chain.from_iterable(islice(selections, 4096)), dtype=np.intp
            ).reshape(-1, active.size)
            chosen_groups = np.sort(groups[selected], axis=1)
            selected = selected[np.all(chosen_groups[:, 1:] != chosen_groups[:, :-1], axis=1)]
            equality = matrix[selected]
            # A zero LU determinant has no unique solution. Near dependence is tested below.
            independent = np.linalg.slogdet(equality)[0] != 0.0
            right_side = rhs[selected[independent]]
            solved_equality = equality[independent]
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                point = np.linalg.solve(solved_equality, right_side[..., None])[..., 0]
            finite = np.all(np.isfinite(point), axis=1)
            if np.any(~finite):
                # Near-dependent planes can meet beyond the floating-point range. The earlier
                # rank-first path skipped these choices. Preserve that rule without making
                # every infeasible finite intersection pay for a numerical-rank check.
                if np.any(np.linalg.matrix_rank(solved_equality[~finite]) == active.size):
                    raise GeometryUnavailableError(
                        "planar intersection arithmetic is unavailable",
                        status="arithmetic-unavailable",
                    )
                point, solved_equality = point[finite], solved_equality[finite]
            # A vertex lies in the unit box and on the retained side of every cut.
            projections = np.matmul(matrix[:number_planes], point[..., None])[..., 0]
            feasible = (
                np.all(point >= -bound_tolerance, axis=1)
                & np.all(point <= 1.0 + bound_tolerance, axis=1)
                & np.all(projections >= values - tolerance, axis=1)
            )
            feasible_indices = np.flatnonzero(feasible)
            stable = np.linalg.matrix_rank(solved_equality[feasible_indices]) == active.size
            vertices.append(np.clip(point[feasible_indices[stable]], 0.0, 1.0))
        unit = np.unique(np.vstack(vertices), axis=0)
        if not unit.shape[0]:
            return candidates, (empty_points, empty_facets, 0.0)
        full_unit = np.zeros((unit.shape[0], self.bounds.dimension))
        full_unit[:, active] = unit
        physical = effective_bounds.interpolate(full_unit)
        physical[:, fixed_mask] = fixed[fixed_mask]
        points = physical[:, free]
        if active.size == 1:
            order = np.argsort(unit[:, 0])
            points, unit = points[order], unit[order]
            index = np.arange(points.shape[0], dtype=int).reshape(-1, 1)
            length = Box(points[0], points[-1]).measure if free.size == 1 else 0.0
            return candidates, (points, index, length)
        if unit.shape[0] <= active.size or np.linalg.matrix_rank(unit - unit[0]) < active.size:
            return candidates, (points, empty_facets, 0.0)
        # SciPy loads at the first hull, so importing designoptpy.sso stays light.
        # The except clause below needs QhullError in this scope.
        from scipy.spatial import ConvexHull, QhullError

        try:
            hull = ConvexHull(unit)
        except QhullError as error:
            raise GeometryUnavailableError(
                "planar hull arithmetic is unavailable", status="arithmetic-unavailable"
            ) from error
        used = np.unique(hull.simplices)
        hull_points = points[used]
        remap = np.empty(points.shape[0], dtype=int)
        remap[used] = np.arange(used.size)
        measure = float(
            hull.volume * Box(effective_bounds.lower[free], effective_bounds.upper[free]).measure
        )
        return candidates, (hull_points, remap[hull.simplices], measure)

    def convex_hull_evidence(
        self,
        tolerance: float = 1e-9,
        fixed_variables: ArrayLike | None = None,
        *,
        maximum_candidates: int | None = 1_000_000,
    ) -> PlanarHullEvidence:
        """Return geometry and completion status while retaining this candidate.

        Completed empty regions have zero measure. Limits produce ``None`` vertices, facets,
        and measure, with an explicit status. Invalid arguments still raise validation errors.

        Parameters
        ----------
        tolerance : float
            Nonnegative plane tolerance after unit-box normalization.
        fixed_variables : array_like or None
            One value per coordinate. NaN marks a free coordinate.
        maximum_candidates : int or None, default=1_000_000
            Positive intersection-count cap. ``None`` removes this cap.

        Returns
        -------
        PlanarHullEvidence
            Reconstruction arrays, measure, completion flag, and explicit status.
            Undefined geometry, without evidence and without ``sampling_bounds``, has ``None``
            arrays and ``undefined`` status. A pending region reconstructs its envelope box.

        Notes
        -----
        Reconstruction delegates to :meth:`convex_hull`. This reporting boundary converts
        geometry limits into evidence while retaining the usable candidate region.
        """
        if self.definition is None and self.sampling_bounds is None:
            return PlanarHullEvidence(None, None, None, False, "undefined")
        try:
            vertices, simplices, measure = self.convex_hull(
                tolerance, fixed_variables, maximum_candidates=maximum_candidates
            )
        except GeometryUnavailableError as error:
            return PlanarHullEvidence(None, None, None, False, error.status)
        return PlanarHullEvidence(vertices, simplices, measure, True, "complete")


def _exact_dependence_groups(matrix: FloatArray) -> IntArray:
    """Group the rows of a plane matrix that are exactly equal or exactly opposite.

    Parameters
    ----------
    matrix : FloatArray, shape (n_rows, d)
        Finite plane rows, such as the reduced cut rows and the unit-box faces of
        :meth:`PlanarRegion.convex_hull`.

    Returns
    -------
    IntArray, shape (n_rows,)
        Group number of each row. Two rows share a number exactly when one equals the other
        or its negation, bit for bit; signed zeros count as equal.

    Notes
    -----
    Each row is scaled by the sign of its first nonzero entry, and the bytes of the result
    are the key of its group. Two rows of one group are linearly dependent in exact
    arithmetic, so a plane choice that holds both has no unique intersection point.
    """
    groups = np.empty(matrix.shape[0], dtype=np.intp)
    keys: dict[bytes, int] = {}
    for index, row in enumerate(matrix):
        nonzero = np.flatnonzero(row)
        canonical = -row if nonzero.size and row[nonzero[0]] < 0.0 else row
        # Adding zero turns -0.0 into 0.0, so the bytes are equal exactly when the values are.
        groups[index] = keys.setdefault((canonical + 0.0).tobytes(), len(keys))
    return groups


def planar_cut_candidates(
    remove: ArrayLike,
    keep: ArrayLike,
    *,
    slack: float = 0.5,
) -> tuple[PlanarCut, ...]:
    """Construct separating planes from a rejected point toward retained references.

    Parameters
    ----------
    remove : array_like
        One finite rejected vector with shape ``(dimension,)``.
    keep : array_like
        Finite retained reference matrix with shape ``(n_keep, dimension)``.
    slack : float
        Interpolation fraction between rejected and retained boundary evidence.

    Returns
    -------
    tuple[PlanarCut, ...]
        Candidate separating half-spaces. Costs are assigned independently by
        the configured cut-ranking strategy.

    Raises
    ------
    ValueError
        A retained span, coordinate difference, or direction ratio is outside the
        floating-point range (see :class:`PlanarCut`).

    Notes
    -----
    Each cut stores the retained-row spans as its normalization. Its direction is the
    normal divided by those spans. A zero span uses the value one.
    Each retained row and the retained centroid define a direction from the rejected point.
    The anchor interpolates along that direction. A proposal can exclude other retained rows;
    selection must examine the resulting geometry.
    """

    rejected = as_float_array(remove, name="remove")
    retained = as_float_array(keep, name="keep")
    if rejected.ndim != 1 or retained.ndim != 2 or retained.shape[1] != rejected.size:
        raise ValueError("remove/keep dimensions differ")
    if not 0 <= slack <= 1:
        raise ValueError("slack must lie in [0, 1]")
    if retained.shape[0] == 0:
        return ()
    center = np.mean(retained, axis=0)
    references = np.vstack((retained, center[None, :]))
    scale = np.ptp(retained, axis=0)
    scale = np.where(scale != 0, scale, 1.0)
    cuts: list[PlanarCut] = []
    for reference in references:
        normal = reference - rejected
        if not np.any(normal != 0):
            continue
        cuts.append(PlanarCut(rejected * slack + reference * (1 - slack), normal, scale))
    return tuple(cuts)


def planar_trimming_candidates(
    samples: ArrayLike,
    remove_index: int,
    is_keep: ArrayLike,
    *,
    reference_designs: str = "keep",
    trimming_slack: float = 0.5,
    consider_only_keep_in_slack: bool = True,
    normalize_variables: bool = True,
    tolerance: float | None = None,
    membership_tolerance: float | None = None,
    maximum_candidates: int | None = None,
) -> tuple[BoolArray, tuple[PlanarCut, ...]]:
    """Construct planar removal masks and cuts from labeled samples.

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
    reference_designs : str
        ``all`` uses all n rows except the target. ``keep``, the default, uses
        preferred keep rows. ``boundary`` and ``boundary-center`` use kept
        coordinate minima/maxima. ``center`` uses only their centroid, the
        coordinate-wise mean. Every mode appends that centroid. See the table
        below for candidate counts and search breadth.
    trimming_slack : float
        Fraction in [0, 1], default 0.5. Zero uses the full allowed displacement
        to limiting retained-side evidence; 0.5 uses half; one leaves the anchor
        at the target. This is not interpolation to the centroid.
    consider_only_keep_in_slack : bool
        If true, only preferred keep rows limit plane displacement, default
        true. Otherwise every retained-side row may limit it. The target itself
        can then limit displacement and remain retained.
    normalize_variables : bool
        If true, divide planar distances by the retained rows' per-variable
        spans before constructing and positioning the cuts, default true.
        Equal fractions of nonzero ranges receive equal weight. This can change
        normals, ranking, and retained geometry. A zero span uses physical scale
        one; normalization is a scientific weighting choice as well as scaling.
    tolerance : float | None
        Nonnegative proposal tolerance in normalized projection units. A row whose projection
        beyond the target plane is at most this value is an eligible limiting reference.
        ``None`` uses the pairwise rounding allowance of :func:`planar_deficits`. It selects
        references only; it never moves an anchor.
    membership_tolerance : float | None
        Nonnegative membership tolerance used to replay the removal masks, as in
        :meth:`PlanarRegion.classify`. ``None``, the default, uses the pairwise rounding
        allowance. :meth:`PlanarRegion.propose_trimming` passes the region's ``tolerance``.
    maximum_candidates : int | None
        Optional nonnegative cap on the candidate count, default ``None`` (no cap). The count
        is the number of selected references plus one for the centroid, before equal normals
        merge (the "References before centroid" column of the table below, plus one). The
        check runs after the input checks and after the zero-proposal return of an all-false
        ``is_keep``, before any distance work.

    Returns
    -------
    tuple[BoolArray, tuple[PlanarCut, ...]]
        Removal matrix with shape ``(n_samples, n_cuts)`` and aligned planar cuts.
        True marks a removed sample, whether preferred keep evidence or the
        target. Each column equals the planar membership test of its cut with
        ``membership_tolerance``. Inspect target removal and preferred-row loss for each column.
        Coincident references or an all-false ``is_keep`` give zero columns without an
        arithmetic failure.

    Raises
    ------
    GeometryUnavailableError
        The candidate count exceeds ``maximum_candidates`` (status ``work-limit``). The
        message names the count and the cap. This error is not a
        :class:`TrimmingGeometryUnavailableError`, so a caller that catches only the
        arithmetic error does not hide a work limit.
    TrimmingGeometryUnavailableError
        A span, distance, projection, anchor, or cut direction is outside the
        floating-point range. Unavailable arithmetic never means an empty proposal.
    TypeError
        A setting has the wrong type: a switch is not Boolean, or ``maximum_candidates`` is
        neither ``None`` nor an integer.
    ValueError
        Samples or settings are invalid, ``membership_tolerance`` is negative or not finite,
        or ``maximum_candidates`` is negative.

    Notes
    -----
    Distances are ``(target - row) / scale`` in the selected variable normalization.
    Normals point from the target toward reference rows. For each normal ``n`` and row ``x``,
    the raw projection is ``r = distance @ n``. It is positive beyond the target plane, on
    the side to be removed. Rows with ``r - allowance <= 0`` are eligible, where the allowance
    is ``tolerance`` or the pairwise rounding allowance. With ``consider_only_keep_in_slack``,
    only eligible keep rows count. The slack is ``max(0, min(-r))`` over those rows, the raw
    gap to the nearest eligible row. The anchor moves from the target by that slack times
    ``1 - trimming_slack``. Without an eligible row, displacement is zero. Slack one leaves the
    target on the plane; inclusive planar membership retains it. Other allowed evidence can
    also prevent target removal.

    The tolerance chooses references, the raw geometry places the anchor, and the installed
    membership test produces the mask. Only this split makes the masks equal to the rows that
    applying the cut removes, the claim of :attr:`PlanarRegion.exact_proposal_masks`. A
    tolerance that also shifted the anchor or the mask would make a mask claim removals that
    membership does not apply, or miss removals that it does apply.

    The reference modes have these candidate-count upper bounds. Here n is the
    sample count, k is the preferred keep count, and d is the dimension.

    ================= ============================== =====================
    Mode              References before centroid     Candidate upper bound
    ================= ============================== =====================
    all               Every row except target        n
    keep              Preferred keep rows            k + 1
    boundary          Kept coordinate extrema        min(2*d, k) + 1
    boundary-center   Kept coordinate extrema        min(2*d, k) + 1
    center            None                           1
    ================= ============================== =====================

    Coordinate extrema select one row attaining each kept minimum or maximum.
    They do not enumerate a complete geometric boundary. The centroid is always
    appended, so both boundary spellings currently use the same evidence.
    Coincident references can reduce the actual count. More references require
    more sample-by-proposal comparisons and can reveal a different retained
    half-space. Restricted modes save work but can miss useful cuts. Even all
    examines only these sample-derived directions, not every possible plane.
    """

    points, keep = _proposal_inputs(samples, remove_index, is_keep)
    # The options record validates every keyword setting and normalizes the reference mode.
    options = PlanarTrimmingOptions(
        reference_designs,
        trimming_slack,
        consider_only_keep_in_slack,
        normalize_variables,
        tolerance,
        maximum_candidates,
    )
    return _planar_trimming_candidates(points, remove_index, keep, options, membership_tolerance)


def _planar_trimming_candidates(
    points: FloatArray,
    remove_index: int,
    keep: BoolArray,
    options: PlanarTrimmingOptions,
    membership_tolerance: float | None,
) -> tuple[BoolArray, tuple[PlanarCut, ...]]:
    """Construct planar removal masks and cuts from checked rows and a validated record.

    :func:`planar_trimming_candidates` checks its rows and builds the options record from its
    keywords; :meth:`PlanarRegion.propose_trimming` checks its rows and passes the record that
    the region validated at construction. Both then run this function, so the record is not
    unpacked and built again for every proposal.

    Parameters
    ----------
    points : FloatArray, shape (n_samples, dimension)
        Nonempty finite sample rows.
    remove_index : int
        Checked zero-based index of the target row.
    keep : BoolArray, shape (n_samples,)
        Preferred keep rows.
    options : PlanarTrimmingOptions
        Validated proposal settings; see :func:`planar_trimming_candidates`.
    membership_tolerance : float or None
        Membership tolerance that replays the removal masks.

    Returns
    -------
    tuple[BoolArray, tuple[PlanarCut, ...]]
        Removal matrix and aligned cuts, as :func:`planar_trimming_candidates` returns them.

    Raises
    ------
    GeometryUnavailableError
        The candidate count exceeds ``options.maximum_candidates`` (status ``work-limit``).
    TrimmingGeometryUnavailableError
        Proposal arithmetic is outside the floating-point range.
    ValueError
        ``membership_tolerance`` is a Boolean, negative, or not finite.
    """
    mode = options.reference_designs
    trimming_slack = options.trimming_slack
    consider_only_keep_in_slack = options.consider_only_keep_in_slack
    normalize_variables = options.normalize_variables
    tolerance = options.tolerance
    if membership_tolerance is not None and (
        isinstance(membership_tolerance, bool)
        or not np.isfinite(membership_tolerance)
        or membership_tolerance < 0
    ):
        raise ValueError("membership_tolerance must be finite and nonnegative or None")
    if not np.any(keep):
        # Without a keep reference no cut can be constructed. Zero proposals state that fact;
        # they are not a proposal that removes no rows.
        return np.empty((points.shape[0], 0), dtype=bool), ()
    retained = points[keep]
    if mode == "all":
        references = np.delete(points, remove_index, axis=0)
    elif mode == "keep":
        references = retained
    elif mode in {"boundary", "boundary-center"}:
        boundary = np.unique(
            np.concatenate((np.argmin(retained, axis=0), np.argmax(retained, axis=0)))
        )
        references = retained[boundary]
    else:  # center
        references = np.empty((0, points.shape[1]))
    # The cap counts the selected references and the centroid before equal normals merge, and
    # it applies before any distance work.
    count = references.shape[0] + 1
    _check_candidate_count(
        count, options.maximum_candidates, f"planar trimming needs {count} candidates"
    )
    scale = np.ptp(retained, axis=0) if normalize_variables else np.ones(points.shape[1])
    if not np.all(np.isfinite(scale)):
        raise TrimmingGeometryUnavailableError(
            "planar trimming span is outside the floating-point range"
        )
    scale = np.where(scale != 0, scale, 1.0)
    references = np.vstack((references, np.mean(retained, axis=0)))
    remove = points[remove_index]
    with np.errstate(over="ignore", invalid="ignore"):
        directions = (references - remove) / scale
    if not np.all(np.isfinite(directions)):
        raise TrimmingGeometryUnavailableError(
            "planar trimming arithmetic is outside the floating-point range"
        )
    normals = unit_directions(directions[np.any(directions != 0.0, axis=1)])
    if points.shape[1] == 1:
        normals = np.unique(np.sign(normals), axis=0)
    if normals.shape[0] == 0:
        return np.empty((points.shape[0], 0), dtype=bool), ()

    # A nonfinite projection is reported below as unavailable arithmetic.
    with np.errstate(over="ignore", invalid="ignore"):
        distance = remove - points
        coefficients = normals / scale
        # Raw projection beyond the target plane: positive on the side to be removed.
        raw = distance @ coefficients.T
    anchors = np.broadcast_to(remove, (normals.shape[0], remove.size)).copy()
    if trimming_slack < 1:
        # Only limiting rows can set the gap: the keep rows with consider_only_keep_in_slack,
        # otherwise every row. The mask replay below still reads raw for all rows.
        limiting: BoolArray | slice = keep if consider_only_keep_in_slack else slice(None)
        limiting_raw = raw[limiting]
        if tolerance is None:
            # The product runs over all rows and is then sliced. A product of the row subset
            # could round differently in the last bit and change an eligibility decision.
            with np.errstate(over="ignore", invalid="ignore"):
                magnitude = np.abs(distance) @ np.abs(coefficients).T
            allowance: FloatArray | float = (
                planar_rounding_factor(points.shape[1]) * np.finfo(float).eps * magnitude[limiting]
            )
        else:
            allowance = float(tolerance)
        # The tolerance only selects the eligible references; the raw gap sets the anchor.
        eligible = limiting_raw - allowance <= 0
        gap = np.min(np.where(eligible, -limiting_raw, np.inf), axis=0)
        slack_per_plane = np.where(np.isfinite(gap), np.maximum(gap, 0.0), 0.0)
        displacement = (1 - trimming_slack) * slack_per_plane
        # A normalized displacement moves each physical coordinate by its span.
        anchors += normals * scale * displacement[:, None]
    if not (
        np.all(np.isfinite(raw))
        and np.all(np.isfinite(anchors))
        and np.all(np.isfinite(coefficients))
    ):
        raise TrimmingGeometryUnavailableError(
            "planar trimming arithmetic is outside the floating-point range"
        )
    # Check all cuts at once with the rules of the PlanarCut constructor, then store read-only
    # rows of the checked arrays instead of validating and copying every cut again. The cut
    # directions are the coefficients of the projection pass: the same quotient, computed once.
    if not np.all(np.any(normals != 0.0, axis=1)):
        raise ValueError("inward_normal must be nonzero")
    if not np.all(np.any(coefficients != 0.0, axis=1)):
        raise ValueError(
            "planar cut direction inward_normal / normalization is outside the floating-point range"
        )
    anchors = read_only_array(anchors, dtype=np.float64)
    normals = read_only_array(normals, dtype=np.float64)
    normalization = read_only_array(scale, dtype=np.float64)
    cut_directions = read_only_array(coefficients, dtype=np.float64)
    cuts = tuple(
        PlanarCut._from_checked(anchor, normal, normalization, direction)
        for anchor, normal, direction in zip(anchors, normals, cut_directions, strict=True)
    )
    # Most shifted distances follow from the first pass. Rows near a decision boundary use
    # the installed membership test, so the shortcut cannot change a removal label.
    try:
        removal = _shifted_plane_masks(
            raw, remove, anchors, cut_directions, points, membership_tolerance
        )
    except GeometryUnavailableError as error:
        raise TrimmingGeometryUnavailableError(
            "planar trimming arithmetic is outside the floating-point range"
        ) from error
    return np.asarray(removal, dtype=bool), cuts


def _shifted_plane_masks(
    first_distance: FloatArray,
    first_anchor: FloatArray,
    anchors: FloatArray,
    coefficients: FloatArray,
    points: FloatArray,
    tolerance: float | None,
) -> BoolArray:
    """Return shifted-plane removal labels, recomputing rows inside a rounding band.

    Parameters
    ----------
    first_distance : FloatArray, shape (n_samples, n_cuts)
        Raw projections of ``points`` onto planes through ``first_anchor``.
    first_anchor : FloatArray, shape (dimension,)
        Common anchor of the first projection pass.
    anchors, coefficients : FloatArray, shape (n_cuts, dimension)
        Anchor and direction of each shifted plane, the rows of ``cut.anchor`` and
        ``cut.direction`` of the proposed cuts. The directions are the coefficients of the
        first pass.
    points : FloatArray, shape (n_samples, dimension)
        Finite query rows in double precision.
    tolerance : float or None
        Membership tolerance. ``None`` uses the pairwise rounding allowance.

    Returns
    -------
    BoolArray, shape (n_samples, n_cuts)
        Exactly the removal labels of ``planar_deficits(cuts, points, tolerance) > 0`` for the
        cuts with these anchors and directions.

    Notes
    -----
    Moving an anchor from ``a`` to ``A`` adds ``(A-a) @ coefficient`` to every raw
    projection of its plane. Floating-point sums can round the two forms differently.
    Let ``E`` bound the sum of absolute coordinate terms before and after the move.
    A band of ``(2*dimension+10)*eps*E + tiny`` covers the forward errors of the
    sums, differences, and final addition, in any summation order. ``tiny`` is the smallest
    normal float64 value and covers product underflow. The automatic membership allowance
    ``K*eps*L``, with ``K = max(10, dimension + 2)`` and the term magnitude ``L <= E``, lies
    between zero and ``(K+1)*eps*E`` after rounding. A value beyond this band has the same
    sign as direct evaluation. A row with any uncertain plane is recomputed for every plane
    with :func:`stacked_planar_deficits`, whose coordinate-order sums do not depend on the batch.
    Nonfinite bounds use a full pass. The shortcut changes work only; it cannot declare an
    uncertain label.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        shift = anchors - first_anchor
        reach = np.max(np.abs(first_anchor - points), axis=0) + np.abs(shift)
        magnitude = np.sum(reach * np.abs(coefficients), axis=1)
        if np.any(~np.isfinite(2.0 * reach)) or np.any(~np.isfinite(2.0 * magnitude)):
            return np.asarray(
                stacked_planar_deficits(anchors, coefficients, points, tolerance) > 0, dtype=bool
            )
        if tolerance is not None and np.any(~np.isfinite(tolerance + 2.0 * magnitude)):
            # A direct distance-minus-tolerance may overflow on the retained side.
            # Preserve that arithmetic-unavailable result instead of returning a shortcut label.
            return np.asarray(
                stacked_planar_deficits(anchors, coefficients, points, tolerance) > 0, dtype=bool
            )
        estimate = first_distance + np.sum(shift * coefficients, axis=1)
        epsilon = np.finfo(float).eps
        band = (2 * points.shape[1] + 10) * epsilon * magnitude + np.finfo(float).tiny
        lower = 0.0 if tolerance is None else tolerance
        upper = (
            (planar_rounding_factor(points.shape[1]) + 1.0) * epsilon * magnitude
            if tolerance is None
            else tolerance
        )
        removal = estimate > upper + band
        retained = estimate <= lower - band
        uncertain_rows = np.any(~removal & ~retained, axis=1)
    if np.any(uncertain_rows):
        removal[uncertain_rows] = (
            stacked_planar_deficits(anchors, coefficients, points[uncertain_rows], tolerance) > 0
        )
    return np.asarray(removal, dtype=bool)
