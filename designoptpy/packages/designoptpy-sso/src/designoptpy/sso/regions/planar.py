# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Planar candidate regions: a design box cut by half-spaces.

A half-space is a plane and every point on one side of it. A :class:`PlanarCut` stores one
half-space by an anchor point on the plane and an inward normal that points to the retained
side. A :class:`PlanarRegion` is the intersection of the design bounds, an envelope box, and
its cuts, so it is a convex polytope. Membership includes the planes. Growth moves the envelope
and the planes outward within the design bounds.

Terms
-----
The :mod:`designoptpy.sso.regions.base` module docstring defines the envelope, the pending
region, and the uninitialized region of a cut region. An uninitialized planar region also has
no hull evidence.

Unit-box coordinates
    ``u = (x - lower) / widths`` over the coordinates of positive width. A cut
    ``x @ w >= a @ w`` becomes ``m @ u >= t`` with ``m = widths * w``. Division by ``|m|`` gives
    its unit normal and threshold. Redundancy checks and reconstruction work in these
    coordinates, so physical units do not decide rank, redundancy, or feasibility.

Redundancy
----------
A cut is redundant when the bounds and the other cuts imply it. A redundant cut excludes no
point, so removing it does not change the region, and keeping it is always safe. The exact
checks therefore put every tolerance on the keep side.

- Equal-normal rule. Of the cuts whose unit normals are bitwise equal, only the strictest stays.
  This rule needs no linear program. Nearly parallel cuts are not grouped, because a narrow
  strip between them can be a necessary part of the region.
- Exact rule (:func:`prune_planar_cuts`). A bounded linear program minimizes the projection of
  a cut on its unit normal over the bounds and the other cuts. A minimum of at least the
  threshold plus the redundancy margin proves the cut redundant.
- Non-redundancy witness. A point that satisfies every other cut and whose projection lies
  below the threshold of the cut plus the margin. Without the cut, the region would accept that
  point, so a witness proves that the cut is needed. A witness stays valid while new cuts leave
  it on their retained side, and removing cuts never invalidates it. A region stores the
  witnesses of its last check, so a later check solves linear programs mainly for new cuts and
  for cuts whose witness a new cut excludes. Every stored witness is tested again before use.
- Witness rule (:func:`prune_planar_cuts_by_witness`). It solves no linear program. It projects
  evidence rows onto each plane, keeps a cut with a witness, and removes an older cut without
  one. A failed search proves nothing: the rows can miss a face that the cut bounds. This rule
  can therefore remove a cut that still bounds the region, and the region can then accept bad
  designs.

The measure of a region with cuts is a repeatable Monte Carlo estimate, not an analytic polytope
volume: the fraction of uniform samples of the sampling box that the region accepts, times the
box volume.

Trimming proposals (:func:`planar_trimming_candidates`) construct candidate planes between a
rejected row and retained rows. Each removal mask replays the membership test of its cut, so it
marks exactly the rows that applying the cut removes. Planar, bounding-box, and convex-hull
regions use these proposals.

Supported numeric domain: ordinary engineering magnitudes in double precision, with plain
formulas. The :mod:`designoptpy.sso.regions` docstring lists the errors outside it.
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
from designoptpy.core.choices import parse_choice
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
    """Reconstructed planar geometry, or the reason that it is unavailable.

    :meth:`PlanarRegion.convex_hull_evidence` returns this record.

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
        ``complete``: the reconstruction finished. ``undefined``: the region is uninitialized
        (see the module docstring). ``work-limit``: the plane choices exceed ``maximum_candidates``.
        ``arithmetic-unavailable``: an intersection or hull computation left the floating-point
        range or failed in Qhull.
    """

    vertices: FloatArray | None
    simplices: IntArray | None
    measure: float | None
    complete: bool
    status: str


@dataclass(frozen=True, slots=True, eq=False)
class PlanarCut(ImmutableArrayRecord):
    """One half-space cut, stored by an anchor and a scaled inward normal.

    A point is inside when ``point @ direction >= threshold``, where
    ``direction = inward_normal / normalization`` and ``threshold = anchor @ direction``. All
    vectors have shape ``(dimension,)``. The fields are read-only copies.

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
        A vector is empty or not finite, the arrays differ in shape, ``inward_normal`` is zero,
        a ``normalization`` entry is not positive, or the ratio
        ``inward_normal / normalization`` is not finite or is zero in every entry.
    """

    anchor: FloatArray
    inward_normal: FloatArray
    normalization: FloatArray
    # The checked quotient inward_normal / normalization. Construction computes it once, so
    # each half-space test reads it instead of dividing again. Equality ignores it, because
    # the three fields above determine it.
    _direction: FloatArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate the fields, store read-only copies, and compute :attr:`direction` once."""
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

        Proposal generation and growth check many cuts together. This path skips the per-cut
        checks and copies; each field holds the numbers that the constructor would store.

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
        """Return ``inward_normal / normalization``, the finite nonzero inward direction.

        Construction computes it once, so every call returns the same read-only array.
        """

        return self._direction

    @property
    def threshold(self) -> float:
        """Return ``anchor @ direction``, the threshold of ``point @ direction >= threshold``."""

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
    """Remove duplicate, dominated, and redundant half-spaces without changing the region.

    The function applies the equal-normal rule first; the strictest cut of a group stays in its
    own input position. With ``detailed``, each remaining cut then needs a non-redundancy
    witness in the bounds: a supplied witness that still holds, or the minimizer of a bounded
    linear program. A cut whose linear-program minimum reaches its threshold plus
    ``redundancy_margin`` is removed. See the module docstring for these terms.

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
        test that a proven bound decides. ``"screened"`` needs far fewer solver calls when
        many cuts lack a witness: about 0.6 times as many in a component search of the drone
        family example, with identical regions.

    Returns
    -------
    cuts : tuple of PlanarCut
        Nondominated cuts, each in its input order.
    witnesses : tuple of FloatArray or None
        One entry per returned cut. After a detailed check, an array is a non-redundancy
        witness of its cut against the other returned cuts. None means that no witness is
        known: the solve failed or no other cut was left to compare. Without a detailed check,
        the supplied entries are returned unchecked.

    Raises
    ------
    ValueError
        ``redundancy_margin`` is negative or not finite, ``witnesses`` does not have one
        entry per cut, or ``redundancy_proof`` is unknown.
    GeometryUnavailableError
        A unit-box coefficient or threshold is outside the floating-point range.

    Notes
    -----
    The unit normal comes from the unit-box coefficients alone, so cuts with equal
    coefficients, such as one cut moved to other anchors, get bitwise-equal unit normals. A cut
    that is constant on a flat ``bounds`` has no unit normal, so it joins no group. A cut that
    retains or excludes the whole domain needs no rule of its own: the first excludes no point,
    and the second gives the empty set together with any other cuts.

    A supplied witness is accepted when the other cuts accept it within the rounding allowance
    of planar membership. A witness bounds the linear-program minimum from above, so a
    decision can differ from a new linear program only when the minimum lies within rounding
    of the threshold plus the margin. A failed solve keeps its cut without a witness.
    """

    if not np.isfinite(redundancy_margin) or redundancy_margin < 0:
        raise ValueError("redundancy_margin must be finite and nonnegative")
    redundancy_proof = parse_choice(
        redundancy_proof, ("screened", "per-cut"), name="redundancy_proof"
    )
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

    The strictest cut of a group, with the largest threshold, stays in its own input position.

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
    """Apply the equal-normal rule, then remove without proof each older cut without a witness.

    This is the witness rule of the module docstring. After the equal-normal rule, the function
    tests the cuts one at a time, in input order, against the other cuts that are still kept. A
    cut keeps a supplied witness that still holds. Otherwise each evidence row is projected
    orthogonally onto the plane of the cut and clipped to the bounds, and the first projected
    row that holds becomes the witness. A cut with a witness stays, and so does a cut with
    ``is_new`` true. Every other cut is removed. A cut without another kept cut to test against
    stays with its supplied entry.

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
        One entry per kept cut. After a test, an array is a non-redundancy witness of its cut
        against the other returned cuts. None marks a new cut without a witness. A cut without
        another kept cut to test against returns its supplied entry unchecked.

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
    In unit-box coordinates, cut ``i`` reads ``g_i @ u >= h_i`` with a unit row ``g_i``. The
    orthogonal projection of a row ``r`` onto its plane is ``r + g_i * (h_i - g_i @ r)``. The
    witness test is the one of :func:`prune_planar_cuts`. A returned witness is mapped back as
    ``lower + widths * u``; a coordinate with zero domain width takes ``lower``.

    Removing a cut never invalidates the witness of a cut that was kept before, because that
    witness then faces fewer constraints. Because the cuts are tested one at a time, a removal
    makes the tests of later cuts easier: a later cut can keep a witness that a simultaneous
    test against every cut would refuse. Use :func:`prune_planar_cuts` when the represented set
    must not change.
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
    block, with the test of :func:`_witness_holds`.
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
        membership, ``planar_rounding_factor(d) * eps`` times the magnitude of the terms, and
        its projection on cut ``index`` lies below the threshold plus ``margin``.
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
    threshold plus ``2 * margin``, where the per-cut proof removes at a computed minimum of at
    least the threshold plus ``margin``. A keep by a point needs a minimum below the
    threshold, where the per-cut proof keeps below the threshold plus ``margin``. The
    decisions can therefore differ only when a program misses its minimum by more than
    ``margin``, or when a program of the per-cut proof fails: that proof then keeps the cut,
    and a proven bound here can remove it. The witnesses can differ. As in the per-cut proof,
    a cut without another kept cut at its turn stays; only the last cut can meet this case.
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

    The region is the intersection of ``bounds``, the envelope, and every :class:`PlanarCut`
    (see the module docstring for these terms). The region is read-only: updates, trimming,
    and growth return new regions. Text options follow the choice-name rule of
    :mod:`designoptpy.core.choices`. Construction does not check that the region is nonempty.

    Attributes
    ----------
    bounds : Box
        Read-only outer design bounds.
    cuts : tuple[PlanarCut, ...], default=()
        Selected or accumulated planar cuts in component order.
    definition : RegionDefinition | None, default=None
        Retained evidence rows and their labels. ``None`` means that the region has no
        evidence, such as a pending or uninitialized region.
    tolerance : float | None, default=None
        Nonnegative membership tolerance in projected plane coordinates. ``None`` selects the
        rounding allowance of each point-plane pair. Proposals replay their removal masks with
        this tolerance.
    measure_samples : int | None, default=None
        Positive Monte Carlo row count of :attr:`measure`. ``None`` uses
        ``measure_estimation_factor`` rows per evidence row.
    sampling_bounds : Box | None, default=None
        Explicit envelope inside ``bounds``. ``None`` uses the tight box of the in-domain inside
        evidence, or ``bounds`` without evidence. Updates of a region with an envelope, and
        growth, always store an explicit envelope.
    normalize_growth_direction : bool, default=True
        If true, growth computes its directions away from the inside centroid in unit-domain
        coordinates; if false, in physical coordinates. These directions move the evidence
        rows, and the anchors under ``away-from-center``.
    check_redundant_trimming_growth : bool, default=False
        If true, :meth:`expanded` applies the equal-normal rule to the moved cuts. Growth runs
        no detailed check and does not advance the check cadence.
    check_redundant_trimming_update : bool, default=True
        If true, honor ``prune_redundant`` during :meth:`updated`; if false, append cuts
        without update-time redundancy pruning.
    check_duplicate_points_growth : bool, default=False
        If true, remove duplicate evidence rows after growth.
    check_duplicate_points_update : bool, default=True
        If true, remove duplicate evidence rows after an update.
    check_redundancy_cadence : int, default=5
        Positive number of cut-adding updates between detailed-check opportunities. An update
        counts when the region has at least two cuts before the equal-normal rule. Evidence
        refreshes and growth do not count. Tradeoff: a larger cadence saves linear programs,
        but between checks the region keeps cuts that later cuts made redundant. Such a cut
        excludes no point, but its anchor joins later evidence and growth moves it, so the
        cadence can change later iterations and final region quality. A cadence of one checks
        at every counted update. The default is a time choice; its effect on region quality
        was not measured.
    perform_detailed_redundancy_check : bool, default=True
        If true, run the detailed check of ``redundancy_rule`` after the equal-normal rule, at
        a cadence opportunity. Only an update that adds cuts runs it, because only new cuts can
        make earlier cuts redundant.
    measure_estimation_factor : int, default=10
        Positive number of Monte Carlo rows per evidence row when ``measure_samples`` is
        ``None``.
    growth_direction_type : str, default="plane-direction"
        ``plane-direction`` moves each anchor along the outward unit normal of its plane in
        unit-domain coordinates, so every plane moves outward by exactly ``growth_rate``.
        ``away-from-center`` moves each anchor away from the inside centroid.
    compute_variant_score : bool, default=False
        If false, the score of :meth:`classify` is the largest cut deficit. If true,
        ``variant_score_policy`` scores the cut deficits. Both give the same membership.
    variant_score_policy : DeficitScoringPolicy | None, default=None
        Weights and scorers of the variant score, used only when ``compute_variant_score`` is
        true. ``None`` selects ``DeficitScoringPolicy()``. A per-requirement weight vector
        needs one weight per cut.
    redundancy_check_count : int, default=0
        Nonnegative number of counted updates since the detailed-check cadence restarted.
    trimming_options : PlanarTrimmingOptions, default=PlanarTrimmingOptions()
        Read-only removal-proposal settings of :meth:`propose_trimming`.
    shape_definition : str, default="none"
        Evidence rows marked as shape rows: ``none``, ``extremes``, or
        ``extremes-and-anchors``. Component trimming completes shape rows into full designs and
        tries to retain them. Tradeoff: more shape rows can keep larger regions but need more
        sampling work. The choice changes seeded search paths, not the represented geometry.
        ``none`` needs the least work; another problem can favor shape rows.
    move_witnesses_on_growth : bool, default=True
        If true, :meth:`expanded` moves each non-redundancy witness with the anchor of its cut
        (see :meth:`_moved_witnesses`), so the first detailed check after growth solves linear
        programs mainly for new cuts and for cuts whose moved witness fails. False discards
        the witnesses at growth. Tradeoff: in exact arithmetic both keep the same cuts. In
        floating-point arithmetic a cut within rounding of redundancy can stay where a linear
        program would remove it, so cut counts, evidence, and seeded later iterations can
        differ at rounding level.
    extended_update_proof_reuse : bool, default=False
        If true, :meth:`updated` reuses two more kinds of stored points instead of solving
        linear programs: the anchor of each new cut is offered as its witness, and a chain of
        updates keeps the coordinate-bound optima of the last solved :attr:`sampling_box`, also
        through updates whose box nobody read. Every point is tested again before use, so in
        exact arithmetic the cuts and the sampling box are the same. Tradeoff: in
        floating-point arithmetic a cut within rounding of redundancy can stay, and a reused
        coordinate bound keeps the value of its earlier solve. Cut counts, evidence, proposal
        boxes, measure samples, and seeded later iterations can then differ at rounding level.
    redundancy_rule : str, default="exact"
        Rule of the detailed check for cuts without a valid stored witness. ``"exact"``
        removes a cut only with a linear-program proof, so the region never changes.
        ``"witness"`` (opt-in) solves no linear program: it projects the rows of
        ``witness_source`` onto each plane and removes, without proof, each cut without a
        witness that existed before the current update (see
        :func:`prune_planar_cuts_by_witness`). Tradeoff: the witness rule can remove cuts that
        still bound the region. The region then grows within its envelope and can accept bad
        designs, so membership, measure, later trimming, and run statuses can change. Its
        effect on run time and region quality was not measured.
    witness_source : str, default="evidence"
        Rows that the ``"witness"`` rule projects; the ``"exact"`` rule ignores it.
        ``"evidence"`` uses every stored evidence row before the update, then the new rows,
        then the anchors of the cuts that remain after the equal-normal rule. ``"anchors"``
        uses only those anchors. Tradeoff: ``"anchors"`` costs less work, but it usually finds
        fewer witnesses, so it removes more older cuts without proof and gives a larger region.

    Raises
    ------
    TypeError
        A field has an unsupported type, such as a text option that is not a string.
    ValueError
        A field value is outside its domain, a cut dimension differs from ``bounds``, or
        ``sampling_bounds`` does not lie inside ``bounds``.

    Notes
    -----
    A region made by :meth:`updated` or :meth:`expanded` keeps private state that is not
    compared: the non-redundancy witnesses of its last pruning and the coordinate-bound optima
    of its sampling box. The next update reuses them, so it solves fewer linear programs. Under
    the ``"exact"`` rule this state changes only the run time in exact arithmetic. Under the
    ``"witness"`` rule a stored witness that still holds keeps its cut, so the state can also
    change the kept cuts. :func:`dataclasses.replace` and the other construction routes start
    without this state.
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
        """Validate the fields, normalize the flags and text options, and freeze the cut tuple."""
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
        normalized_growth = parse_choice(
            self.growth_direction_type,
            ("plane-direction", "away-from-center"),
            name="growth_direction_type",
        )
        object.__setattr__(self, "growth_direction_type", normalized_growth)
        shape_definition = parse_choice(
            self.shape_definition,
            ("none", "extremes", "extremes-and-anchors"),
            name="shape_definition",
        )
        object.__setattr__(self, "shape_definition", shape_definition)
        redundancy_rule = parse_choice(
            self.redundancy_rule, ("exact", "witness"), name="redundancy_rule"
        )
        object.__setattr__(self, "redundancy_rule", redundancy_rule)
        witness_source = parse_choice(
            self.witness_source, ("evidence", "anchors"), name="witness_source"
        )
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
        """Return the envelope, computed once.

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
        """Return the envelope tightened to the coordinate extrema of the cuts, the proposal box.

        Axis-aligned cuts tighten the box directly. Other cuts need up to ``2 * dimension``
        bounded linear programs at first use. A failed or unavailable calculation returns the
        envelope; membership still tests the cuts, so this fallback does not certify that the
        region is nonempty. Samplers, Monte Carlo measure samples, growth, and plots use this box.

        Returns
        -------
        Box
            The tightened envelope, or the envelope itself.

        Raises
        ------
        ValueError
            The region has a definition but neither ``sampling_bounds`` nor an in-domain
            inside row, so it has no envelope.

        Notes
        -----
        Membership does not use this box: :meth:`classify` tests the envelope itself. This box
        depends on the configured ``tolerance``, so a membership test against it would reject
        points that a larger query tolerance accepts. An update keeps the envelope, not this
        box, so the linear-program rounding of this box never changes a membership label.

        A positive ``tolerance`` accepts ``x @ w >= a @ w - tolerance`` at each cut, the
        half-space of the shifted anchor ``a - tolerance * w / (w @ w)``. The box is tightened
        with these shifted cuts, so samples drawn from it cover the whole accepted set.

        A full set of optima inside the unit box allows reuse. After an update adds cuts, a
        stored point that satisfies the new cuts still attains its coordinate bound, because the
        new region is a subset of the old one that contains the point. Only excluded optima
        need another solve. The point is tested only against the new cuts: an optimum usually
        lies on an earlier plane, where a test against all cuts could fail by rounding. A
        removed cut with positive ``tolerance`` discards this state, because the accepted set
        can then grow. This state changes the work and the rounding of the bounds, not
        membership.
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
            # A solver can round a coordinate just outside the unit box. Keep the bounds,
            # but do not clip the point for reuse. Clipping can violate another cut.
            if not np.all((unit_points >= 0.0) & (unit_points <= 1.0)):
                return value
            optima = envelope.interpolate(unit_points)
            if previous_points is not None:
                optima[reuse] = previous_points[reuse]
            object.__setattr__(self, "_sampling_points", read_only_array(optima, dtype=np.float64))
        return value

    @property
    def membership_box(self) -> Box:
        """Return the envelope, outside which the default :meth:`classify` accepts no point.

        Returns
        -------
        Box
            ``sampling_bounds`` when set, else the tight box of the in-domain inside evidence,
            or ``bounds`` without a definition.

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
        """Return :attr:`sampling_box`, the box that the candidate-space plotters cover.

        The tightened envelope contains the region. An uninitialized region returns ``bounds``.

        Raises
        ------
        ValueError
            The region has a definition but no envelope (see :attr:`sampling_box`).
        """
        return self.sampling_box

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
        """Return the region volume: exact without cuts, otherwise a Monte Carlo estimate.

        Returns
        -------
        float | None
            The exact envelope measure of a region without cuts, such as a pending region; zero
            for a flat box. The estimate of :meth:`estimate_measure` for a region with cuts,
            with its default seed and ``measure_samples`` rows, or ``measure_estimation_factor``
            rows per evidence row without an upper cap. ``None`` for an uninitialized region.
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
        """Return a Monte Carlo estimate of the measure with its sampling uncertainty.

        The :mod:`designoptpy.sso.regions.base` module docstring explains the estimate, its
        Wilson score intervals, and its fixed seed. The region caches one estimate per sample
        count and seed, so another count or seed does not change :attr:`measure`.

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
            cuts returns its exact envelope measure without sampling: zero work,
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
        certify an empty or a full proposal box; see
        :class:`~designoptpy.sso.regions.base.MeasureEstimate`. The batches continue one
        row-major generator stream, and the label of a row does not depend on its batch, so
        every batch size gives the same result, bit for bit.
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
        """Classify sample rows against the cuts and the selected box.

        A row is inside when it lies in the selected box and every cut deficit, its signed
        distance beyond the plane less the tolerance, is zero or negative. :meth:`contains`
        returns the same labels without the scores.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.
        include_bounding_box : bool, default=True
            If true, the selected box is the envelope (:attr:`membership_box`). If false, it is
            ``bounds``, also for a pending region. Neither choice computes the cut-tightened
            :attr:`sampling_box`, so a query solves no linear programs.
        distance_to_plane_tolerance : float | None, default=None
            Nonnegative additive tolerance in projected plane coordinates. Its scale follows the
            stored cut direction, so it need not be a physical distance. ``None`` uses the
            configured ``tolerance``, or, when that is ``None`` too, the rounding allowance of
            each point-plane pair, which domain widths and other rows do not scale.

        Returns
        -------
        RegionClassification
            Membership mask and one ranking score per row. Nonpositive scores
            identify accepted rows. The cut score is combined with the selected box score
            through a maximum. With ``compute_variant_score=False``, the cut score is the
            largest deficit. With true, ``variant_score_policy`` scores the deficit row (see
            :class:`designoptpy.core.evaluation.DeficitScoringPolicy`). Cut scaling and the box
            maximum mean that scores need not be physical distances.

        Raises
        ------
        ValueError
            The samples are not a finite matrix with one column per coordinate, the tolerance
            is negative or not finite, the region has a definition but no envelope, or a row
            lies so far outside the selected box that its box score is not finite.
        GeometryUnavailableError
            A projection or its rounding allowance is not finite (status
            ``arithmetic-unavailable``).

        Notes
        -----
        The selected box is not :attr:`sampling_box`, because that box uses the configured
        ``tolerance`` and would reject points that a larger ``distance_to_plane_tolerance``
        accepts. For example, with envelope ``[0, 1]``, the cut ``x >= 0.5``, and
        ``tolerance=0``, the query tolerance 0.1 accepts ``x = 0.45``, although
        ``sampling_box`` is ``[0.5, 1]``.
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
        include_bounding_box : bool, default=True
            Box selection of :meth:`classify`.
        distance_to_plane_tolerance : float | None, default=None
            Membership tolerance of :meth:`classify`.

        Returns
        -------
        BoolArray, shape (n_samples,)
            True for a member row. The labels equal ``classify(samples, include_bounding_box,
            distance_to_plane_tolerance=...).is_inside`` bit for bit, also with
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
        The method computes no score, so it is cheaper than :meth:`classify` and raises fewer
        errors. It tests the cuts only on the rows inside the box, in stored order and in
        chunks of growing size, and each chunk tests only the rows that the earlier chunks
        kept. An outside row often violates several cuts, so the small first chunks remove most
        outside rows at low cost. Each deficit sums its terms in a fixed order, so it has the
        same bits in any chunk.

        A chunk whose projection is not finite is retested one cut at a time, so only a cut
        that some row still needs can raise. The errors of the scores and of the skipped pairs
        do not occur here: the score-range error of
        :meth:`~designoptpy.core.geometry.Box.classify` for a row far outside the box, the
        errors of ``variant_score_policy``, and a projection that is not finite for a row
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
        """Return the read-only stacked anchors and directions of the cuts, stacked once.

        The region has at least one cut. Both matrices have shape ``(n_cuts, dimension)``.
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
        """Return a new region with these cuts, envelope, and evidence, and all other options.

        Prior cuts and evidence are discarded, and the redundancy-check cadence restarts. Every
        row is labeled by the default membership: the domain, the envelope, and the cuts.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.
        trimming_information : Sequence[PlanarCut] | None, default=None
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
        """Return :meth:`updated` with these samples as new evidence and these cuts.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.
        is_inside : array_like or None, default=None
            Binary labels, one per sample. They are validated but not used: the cuts and the
            envelope determine the labels.
        trimming_information : Sequence[PlanarCut] | None, default=None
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

        The result keeps the envelope of this region and recomputes its :attr:`sampling_box`
        from the envelope and the combined cuts. Under the ``"exact"`` ``redundancy_rule`` an
        update therefore never enlarges the region, whatever new rows it receives. The
        ``"witness"`` rule can remove older cuts that still bound the region, and the region
        then grows within the envelope. A pending region uses its box as the envelope. An
        uninitialized region is generated from the new evidence, as :meth:`generated` without
        ``envelope`` does.

        Parameters
        ----------
        cuts : Sequence[PlanarCut]
            Additional planar cuts in input order.
        definition : RegionDefinition | None, default=None
            Evidence associated with the new cuts; ``None`` supplies no new points.
        prune_redundant : bool, default=True
            Whether to discard redundant cuts. ``check_redundant_trimming_update`` false
            overrides it.
        redundancy_margin : float, default=1e-6
            Redundancy margin of the detailed check, in unit-box projection coordinates (see
            :func:`prune_planar_cuts` and :func:`prune_planar_cuts_by_witness`).
        detailed_redundancy : bool, default=True
            Whether a cadence opportunity may run the detailed check.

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
        Pruning runs only when the combined cuts number at least two. It always applies the
        equal-normal rule. The detailed check of ``redundancy_rule`` runs only at a cadence
        opportunity of an update that adds cuts, with ``perform_detailed_redundancy_check``
        and ``detailed_redundancy`` true. An evidence refresh without cuts, such as the one
        that component trimming makes before ranking, therefore keeps every cut that the
        equal-normal rule keeps. Under the ``"witness"`` rule, a cut counts as new when it
        equals a cut of ``cuts``, and a removal also discards the stored coordinate-bound
        optima, because the region can grow. The detailed check reuses the stored witnesses of
        this region, so a new cut usually costs one or a few linear programs instead of one per
        cut.

        The merged evidence keeps only the coordinate extrema of the earlier evidence (see
        :func:`_extreme_evidence`), then adds the new samples and the anchors of the cuts that
        remain after pruning. Every row gets the label of the default membership of the
        result, so a row outside the kept envelope is labeled outside.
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
        """Return a pending region that is exactly ``initial_box``, with all other options.

        Until evidence arrives, membership is the box, the measure is the box measure (zero
        for a flat box), and growth moves the box faces.

        Parameters
        ----------
        initial_box : Box
            Initial envelope contained within ``bounds``.

        Returns
        -------
        PlanarRegion
            Pending region without cuts and evidence, with a restarted check cadence.
        """
        _validate_contained_box(self.bounds, initial_box, "initial_box")
        return replace(
            self, cuts=(), definition=None, sampling_bounds=initial_box, redundancy_check_count=0
        )

    @property
    def exact_proposal_masks(self) -> bool:
        """Return True: applying a planar proposal removes exactly the members in its mask.

        Component trimming therefore ranks planar proposals on their masks and applies the
        accepted cuts of the selected pass in one update.

        Notes
        -----
        A trial adds one half-space, and each mask replays the membership test of its cut with
        this region's ``tolerance``. Current members already pass the earlier cuts, and the
        applied region keeps the envelope. Redundancy pruning cannot break the claim: the
        ``"exact"`` rule removes only implied cuts, and the ``"witness"`` rule removes only
        older cuts, which every current member satisfies, so a removal can re-admit only rows
        that are not members. Component trimming raises an error on a difference.
        """
        return True

    def propose_trimming(
        self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
    ) -> tuple[BoolArray, tuple[object, ...]]:
        """Propose planar cuts that remove one row, with ``trimming_options``.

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
            Removal matrix and aligned cuts, as :func:`planar_trimming_candidates` returns
            them. Each mask replays the membership test of its cut with this region's
            ``tolerance``.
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
            :class:`PlanarCut` records returned by :meth:`propose_trimming`.
        trial : bool, default=False
            If true, skip the detailed redundancy check. A trial copy can keep cuts that the
            check would remove, but such a cut excludes no point, so the trial has the same
            membership and ranks the proposal alike. Component trimming uses trial copies only
            to read a measure.

        Returns
        -------
        PlanarRegion
            Updated region with the same validated configuration.

        Raises
        ------
        TypeError
            An entry of ``information`` is not a :class:`PlanarCut`.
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
            Nonnegative finite step in unit-domain coordinates, that is, as a fraction of the
            design-domain widths.

        Returns
        -------
        PlanarRegion
            New read-only region expanded within its design bounds. A zero step returns this
            region.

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
        ``check_redundant_trimming_growth``, the equal-normal rule then runs; growth runs no
        detailed check. With ``move_witnesses_on_growth``, each non-redundancy witness moves
        with its anchor (see :meth:`_moved_witnesses`).

        With ``plane-direction`` and no clipped anchor, each stored coordinate-bound optimum
        moved along its axis by the step stays inside every moved plane, because every
        unit-normal entry lies in [-1, 1]. The grown envelope is then already the tightened
        box, up to its earlier rounding allowance, and the grown region solves no linear
        program for its :attr:`sampling_box`.

        The grown evidence keeps every earlier row, the moved copies of the in-domain rows, and
        the anchors of the grown cuts. Every row gets the label of the default membership of the
        grown region. A pending region grows only its envelope. A region with cuts and without
        evidence moves its cuts with the domain center as the growth center, because a grown
        region must relax its cuts; its anchors become its evidence. An uninitialized region is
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
        """Reconstruct the vertices, facets, and measure of the region or of a fixed slice.

        Parameters
        ----------
        tolerance : float, default=1e-9
            Nonnegative finite plane tolerance in unit-box coordinates of the envelope. Box
            faces use a separate machine-precision tolerance.
        fixed_variables : array_like or None, default=None
            One value per coordinate, inside ``bounds``. NaN marks a free coordinate. ``None``
            leaves every coordinate free. Returned vertices contain only free coordinates.
        maximum_candidates : int | None, default=1_000_000
            Positive cap on the plane choices examined; ``None`` sets no cap. The default
            equals the default ``GeometryWorkPolicy.maximum_combinations``.

        Returns
        -------
        tuple[FloatArray, IntArray, float | None]
            Read-only free-coordinate vertices, facet indices, and the measure in that
            free-coordinate space. The arrays can be shared with later calls. An empty region
            has empty arrays and zero measure. A pending region reconstructs its envelope box.
            An uninitialized region returns empty arrays and ``None`` measure.

        Raises
        ------
        ValueError
            ``tolerance`` is negative or not finite, or ``fixed_variables`` does not have one
            value per coordinate inside ``bounds``.
        GeometryUnavailableError
            The plane choices exceed ``maximum_candidates`` (status ``work-limit``), or the
            intersection or hull arithmetic is unavailable (status ``arithmetic-unavailable``).
            :meth:`convex_hull_evidence` reports these limits instead of raising.

        Notes
        -----
        Reconstruction works in the unit-box coordinates of the envelope, so physical units do
        not decide rank or feasibility. Let d count the free coordinates of positive envelope
        width. At a vertex of a bounded polytope, d independent plane equations fix those
        coordinates. The method removes the cuts that hold on the whole envelope, enumerates
        the choices of d planes among the m remaining cuts and box faces, skips rank-deficient
        systems, and keeps the intersections that satisfy every half-space and box bound. This
        can need ``m choose d`` solves, which ``maximum_candidates`` bounds.

        The measure uses all returned free coordinates, not the intrinsic dimension of the
        slice. A line with two free coordinates has zero area; fixing one coordinate can
        instead return its length. A feasible fully fixed slice returns one point with zero
        coordinates and measure one, the zero-dimensional counting convention. An infeasible
        slice is empty with measure zero.

        The region keeps its last completed reconstruction, keyed by ``tolerance`` and the
        fixed values, so a repeated call needs no new enumeration. A repeated call still
        validates its arguments, and a cap below the stored plane-choice count still raises
        the ``work-limit`` error.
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
                # Near-dependent planes can meet beyond the floating-point range. A numerically
                # rank-deficient choice is skipped, and a full-rank one raises. Only these
                # choices pay for the rank check, not every infeasible finite intersection.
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
        """Return the result of :meth:`convex_hull`, or the reason that it is unavailable.

        A work or arithmetic limit becomes a status of the returned record instead of an
        error, so the caller keeps using the region. Invalid arguments still raise the errors
        of :meth:`convex_hull`.

        Parameters
        ----------
        tolerance : float, default=1e-9
            Plane tolerance of :meth:`convex_hull`.
        fixed_variables : array_like or None, default=None
            Fixed slice of :meth:`convex_hull`.
        maximum_candidates : int or None, default=1_000_000
            Plane-choice cap of :meth:`convex_hull`.

        Returns
        -------
        PlanarHullEvidence
            Reconstruction arrays, measure, completion flag, and status. An uninitialized
            region has the ``undefined`` status.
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
    """Construct one plane from a rejected point toward each retained row and their centroid.

    Each cut has the normal ``reference - remove`` and the anchor
    ``slack * remove + (1 - slack) * reference``. Its normalization is the span of the retained
    rows, with one for a zero span. A reference equal to ``remove`` gives no cut. The function
    does not rank the cuts, and a cut can exclude other retained rows.

    Parameters
    ----------
    remove : array_like
        One finite rejected vector with shape ``(dimension,)``.
    keep : array_like
        Finite retained reference matrix with shape ``(n_keep, dimension)``. Zero rows give
        no cut.
    slack : float, default=0.5
        Anchor position in [0, 1] between the reference (zero) and ``remove`` (one).

    Returns
    -------
    tuple[PlanarCut, ...]
        Candidate half-spaces, retained rows first and the centroid last.

    Raises
    ------
    ValueError
        The dimensions differ, ``slack`` lies outside [0, 1], or a span, coordinate
        difference, or direction ratio is outside the floating-point range (see
        :class:`PlanarCut`).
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

    Each candidate plane faces from the target row toward one reference row. Its anchor moves
    from the target toward the nearest eligible row on the retained side. The masks replay the
    membership test of each cut, so they mark exactly the rows that applying the cut removes.
    A proposal need not remove its target or keep every preferred row: inspect both in each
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
    reference_designs, trimming_slack, consider_only_keep_in_slack, normalize_variables
        As in :class:`~designoptpy.sso.regions.trimming.PlanarTrimmingOptions`, with the same
        defaults. The table below gives the candidate count of each reference mode.
    tolerance, maximum_candidates
        As in :class:`~designoptpy.sso.regions.trimming.PlanarTrimmingOptions`, with the same
        defaults.
    membership_tolerance : float | None, default=None
        Nonnegative membership tolerance that replays the removal masks, as in
        :meth:`PlanarRegion.classify`. ``None`` uses the pairwise rounding allowance.
        :meth:`PlanarRegion.propose_trimming` passes the region's ``tolerance``.

    Returns
    -------
    tuple[BoolArray, tuple[PlanarCut, ...]]
        Removal matrix with shape ``(n_samples, n_cuts)`` and aligned planar cuts. True marks
        a removed sample, whether preferred keep evidence or the target. Coincident references
        or an all-false ``is_keep`` give zero columns without an arithmetic failure.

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
    Distances are ``(target - row) / scale``. For each unit normal ``n`` and row, the raw
    projection ``r = distance @ n`` is positive beyond the target plane, on the side to be
    removed. Rows with ``r - allowance <= 0`` are eligible, where the allowance is
    ``tolerance`` or the pairwise rounding allowance. The gap is ``max(0, min(-r))`` over the
    eligible limiting rows, and the anchor moves from the target by the gap times
    ``1 - trimming_slack``. Without an eligible row, the anchor stays at the target, which the
    inclusive plane retains.

    The tolerance chooses rows, the raw geometry places the anchor, and the membership test
    produces the mask. Only this split makes the masks equal to the rows that applying the cut
    removes, the claim of :attr:`PlanarRegion.exact_proposal_masks`.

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

    Coordinate extrema select one row attaining each kept minimum or maximum; they do not
    enumerate a complete geometric boundary. Both boundary modes select the same references.
    Coincident references can reduce the actual count. More references cost more
    sample-by-proposal comparisons and can find a better retained half-space. Restricted modes
    save work but can miss useful cuts. Even ``all`` examines only these sample-derived
    directions, not every possible plane.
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

    The region passes the record that it validated at construction, so a proposal does not
    build the record again.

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
