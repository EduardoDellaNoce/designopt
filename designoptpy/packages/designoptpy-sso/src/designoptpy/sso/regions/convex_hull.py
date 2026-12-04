# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Convex-hull candidate regions: vertices and facet equations fitted to inside evidence.

The convex hull of a point set is the smallest convex set that contains it. Qhull, the hull
library that SciPy calls, returns its vertices and facets. A facet is a flat face of the
boundary. Its equation ``normal @ x + offset <= 0`` keeps a half-space, and the intersection
of the half-spaces is the hull. A row is a member when it lies in the declared domain and every
facet residual is at most the classification tolerance. A residual is a projection on the
stored normal, so it is a physical distance only for a unit normal.

Normalized fitting (``normalize_variables``) fits the hull in the unit coordinates
``u = (x - lower) / width``, which balances coordinates of different scales. A facet
``n @ u + c <= 0`` returns to physical coordinates as
``(n / width) @ x + (c - (n / width) @ lower) <= 0``. The normals are not rescaled to unit
length, so an explicit tolerance keeps its meaning in stored projection units.

A region has one of three states:

- Uninitialized: no hull and no ``sampling_bounds``. Membership is the domain, and the
  measure is unavailable.
- Pending: no hull, with ``sampling_bounds``. The region is exactly that box in membership and
  measure, and growth moves the box faces. Its first fit adds the box corners as prior inside
  evidence, so labels that agree with the box never shrink it. A flat box adds no corners.
- Fitted: vertices and facet equations.

A full-dimensional hull in ``d`` coordinates needs more than ``d`` rows whose differences have
numerical rank ``d``. Rows that fail this test are rank deficient, or too thin relative to their
extent for the relative rank tolerance. A hull does not represent such rows
(:class:`~designoptpy.sso.regions.base.RankDeficientEvidenceError`).

The volume does not decide membership. A full-dimensional hull has a positive volume, so a
physical volume of zero means underflow, and a volume that is not finite means overflow. The
fit then keeps its facets and membership and reports the measure as unavailable. Component
trimming and component SSO treat a region without a measure as unavailable geometry.

Component trimming ranks each proposal on a trial update. A trial with mixed labels costs two
hull fits: a fit of the new inside rows restricts the prior inside evidence, and a fit of the
merged inside rows gives the membership. ``fast_trial_membership`` enables two shortcuts:

- The guarded shortcut fits the rows labeled inside once. It returns the labels when every
  other row lies beyond a support plane of that hull by more than a rounding band. It assumes
  that a hull fit moves each facet outward by at most ``1024 * eps * E``, where ``E`` bounds
  the distance between two domain points. Hull fitting gives no certified bound, so this is a
  numerical allowance, not a proof. It applies to at most three coordinates.
- The single-fit shortcut applies when every prior inside row occurs in the new rows. The new
  labels then override all of them, so the final fit depends only on the new rows, and one fit
  gives the exact membership.

A shortcut does not run the skipped fits, so it does not see their failures. For a proposal
that is not selected, a search can then report complete where full trials would report it
incomplete. A selected proposal still receives the full update.

Supported numeric domain: ordinary engineering magnitudes in double precision, with plain
formulas. The :mod:`designoptpy.sso.regions` docstring lists the errors outside it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import product

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.evaluation import DeficitScoringPolicy
from designoptpy.core.geometry import (
    Box,
    ConvexPolytope,
    HullConsistencyError,
    box_measure,
    convex_hull,
    grow_box,
)

from ..geometry_policy import GeometryUnavailableError
from ._planar_geometry import face_limited_steps, unit_directions
from .base import (
    RankDeficientEvidenceError,
    RegionClassification,
    RegionDefinition,
    TrimmingGeometryUnavailableError,
    _binary_labels,
    _definition_boxes,
    _inside_labels,
    _merge_labeled_evidence,
    _points,
    _strict_logical,
    _validate_contained_box,
    _validate_region_fields,
)
from .planar import planar_trimming_candidates
from .trimming import PlanarTrimmingOptions

_MAXIMUM_BOX_CORNERS = 100_000
"""Largest number of box corners of the first fit of a pending hull: up to 16 coordinates."""


def _spans_every_coordinate(rows: FloatArray, scale: FloatArray) -> bool:
    """Return whether rows span a full-dimensional hull in the fit coordinates ``rows / scale``.

    Parameters
    ----------
    rows : FloatArray, shape (n_rows, d)
        Finite candidate hull rows.
    scale : FloatArray, shape (d,)
        Positive coordinate widths of the fit.

    Returns
    -------
    bool
        True when ``n_rows > d`` and the scaled differences from the first row have numerical
        rank ``d``: two distinct values for one coordinate, otherwise singular values above
        ``max(n_rows, d) * eps * largest singular value``, the default tolerance of
        :func:`numpy.linalg.matrix_rank`.

    Raises
    ------
    GeometryUnavailableError
        Status ``arithmetic-unavailable``: a width, the interval length of one coordinate, a
        scaled difference, or a singular value is not finite, as for ten copies of ``8e307``
        in one column. A False result would call representable evidence rank-deficient.

    Notes
    -----
    For one coordinate, comparing the extreme values gives the answer of the singular-value
    test without a singular value, so repeated rows cannot overflow it. The interval length
    can still overflow, for example on ``[-1e308, 0, 1e308]``. The test then reports unavailable
    arithmetic, because the fit uses that length.
    """
    dimension = int(rows.shape[1])
    if rows.shape[0] <= dimension:
        return False
    unavailable = GeometryUnavailableError(
        "hull rank arithmetic is outside the floating-point range",
        status="arithmetic-unavailable",
    )
    with np.errstate(over="ignore", invalid="ignore"):
        if dimension == 1:
            # The fit takes the interval length, so that length must be finite too.
            if not np.isfinite(np.max(rows) - np.min(rows)):
                raise unavailable
            return bool(np.min(rows) < np.max(rows))
        # An infinite width would divide a coordinate to zero and hide its direction.
        if not np.all(np.isfinite(scale)):
            raise unavailable
        offsets = (rows - rows[0]) / scale
        singular = (
            np.linalg.svd(offsets, compute_uv=False) if np.all(np.isfinite(offsets)) else None
        )
    if singular is None or not np.all(np.isfinite(singular)):
        raise unavailable
    # The small factor comes first, so the product cannot overflow for a finite singular value.
    tolerance = singular[0] * (max(offsets.shape) * np.finfo(float).eps)
    return int(np.count_nonzero(singular > tolerance)) == dimension


def _removed_rows_leave_kept_hull(
    kept: FloatArray, removed: FloatArray, scale: float, trial_rows: int
) -> bool:
    """Return whether the guarded shortcut shows that a hull trial keeps exactly its labels.

    The function fits the kept rows once and uses each unit facet normal, turned away from the
    mean of the kept rows, as a separating direction. It returns True when the mean lies far
    enough inside every support plane and every removed row lies beyond one support plane by
    more than a rounding band. It returns False otherwise, also when the fit fails.

    Parameters
    ----------
    kept : FloatArray, shape (n_kept, d)
        Rows labeled inside, in the fit coordinates. ``d`` is 1, 2, or 3.
    removed : FloatArray, shape (n_removed, d)
        Rows not labeled inside, in the fit coordinates.
    scale : float
        Positive bound ``E`` on the distance between two domain points, in the fit coordinates.
    trial_rows : int
        Upper bound ``N`` of the row count of the trial fits.

    Notes
    -----
    Under the assumption below, the guards prove the result. Notation, all in the fit
    coordinates: ``K`` holds the kept rows, ``P`` is their exact hull, and ``c`` is their mean.
    For a unit facet normal ``n`` of ``P``, the support value ``h(n)`` is the largest
    ``(k - c) @ n`` over ``K``. The inradius ``R`` is the smallest ``h(n)``, so the ball of
    radius ``R`` around ``c`` lies in ``P``. The radius ``D`` is the largest distance from ``c``
    to a kept row. The gap of a removed row ``r`` is the largest ``(r - c) @ n - h(n)``, and the
    distance from ``r`` to ``P`` is at least this gap. A support plane holds every kept row
    whatever the accuracy of its normal, so a positive gap always proves that the row lies
    outside the exact hull.

    Assumption: the membership of a hull fit of a row set ``Q`` lies within the exact facets of
    the hull of ``Q``, each moved outward by at most ``T = 1024 * eps * E``. ``T`` holds the
    automatic classification tolerance (at most ``max(10, d + 2) * eps * E`` for ``d``
    coordinates), the rounding of the coordinate differences, and the rounding of the facet
    normals over the distance ``E``. Hull fitting gives no certified bound, so this is a
    numerical allowance, not a proved bound.

    Proof. The guard requires ``R >= T``, ``R > 2 * N**1.5 * eps * E``, and a gap above
    ``4 * T * D / R`` for every removed row.

    1. Moving each facet of a hull outward by ``T`` scales the hull around ``c`` by at most
       ``1 + T / R``, because each facet lies at distance ``h >= R`` from ``c``. A point of the
       moved hull therefore lies within ``T * D / R`` of the hull.
    2. The trial first fits ``K``. It keeps an earlier inside row only when that fit accepts
       it, so by step 1 such a row lies within ``T * D / R`` of ``P``.
    3. The trial then fits ``Q``, the union of ``K`` and those rows. A member of that fit lies
       within ``2 * T * D / R`` of the hull of ``Q``, and within ``3 * T * D / R`` of ``P``.
    4. A removed row lies farther than ``4 * T * D / R`` from ``P``, so it is not a member. The
       margin from 3 to 4 holds the rounding of the gap.
    5. A removed row differs from every kept row, because its gap is positive. The merge of
       repeated rows therefore keeps every kept row inside, and each one is a member because
       each classification plane lies at or beyond the outermost fitted row.
    6. Each direction gives ``K`` a width of at least ``2 * R``, so the smallest singular value
       of the row differences is at least ``R``. The rank tests allow at most
       ``N**1.5 * eps * E``, so both trial fits pass them.

    The trial membership therefore equals the labels, and the two trial fits are not needed
    for the ranking. A selected proposal still receives the full update, and component
    trimming compares its membership with the labels.

    Limits: a removed row within the band, a thin hull, or more than three coordinates gives
    False, so the full trial runs. Skipping the trial fits also skips their errors for a
    proposal that is not selected. Step 6 excludes the rank error, but in three coordinates a
    sliver facet of the fit of ``Q`` can still fail the hull consistency check of a full
    trial. With the guard, that error appears only if the proposal is selected.
    """
    dimension = kept.shape[1]
    measure = 0.0
    if dimension == 1:
        facets = np.array([[np.argmin(kept[:, 0])], [np.argmax(kept[:, 0])]])
        normals = np.array([[-1.0], [1.0]])
    else:
        # SciPy loads at the first hull, so importing designoptpy.sso stays light.
        # The except clause below needs QhullError in this scope.
        from scipy.spatial import ConvexHull as ScipyConvexHull
        from scipy.spatial import QhullError

        try:
            hull = ScipyConvexHull(kept)
        except (QhullError, ValueError):
            # Rows without a hull and other fit failures belong to the full trial.
            return False
        facets = hull.simplices
        measure = float(hull.volume)
        first = kept[facets[:, 0]]
        if dimension == 2:
            edge = kept[facets[:, 1]] - first
            normals = np.column_stack((edge[:, 1], -edge[:, 0]))
        else:
            normals = np.cross(kept[facets[:, 1]] - first, kept[facets[:, 2]] - first)
    if not np.isfinite(measure):
        return False
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths == 0.0):
        return False
    normals = normals / lengths[:, None]
    center = np.mean(kept, axis=0)
    # Turn each normal away from the mean of the kept rows.
    inward = np.sum((kept[facets[:, 0]] - center) * normals, axis=1) < 0.0
    normals[inward] = -normals[inward]
    support = np.max((kept - center) @ normals.T, axis=0)
    inradius = float(np.min(support))
    radius = float(np.max(np.linalg.norm(kept - center, axis=1)))
    eps = float(np.finfo(float).eps)
    plane_allowance = 1024.0 * eps * scale
    if inradius < plane_allowance or inradius <= 2.0 * trial_rows**1.5 * eps * scale:
        return False
    # The ratio comes first, so a tiny domain cannot underflow the band to zero.
    band = 4.0 * plane_allowance * (radius / inradius)
    if not (band > 0.0 and np.isfinite(band)):
        return False
    gap = np.max((removed - center) @ normals.T - support, axis=1)
    return bool(np.all(gap > band))


@dataclass(frozen=True, slots=True, eq=False)
class ConvexHullRegion(ImmutableArrayRecord):
    """Convex candidate region represented by vertices and facet equations.

    The module docstring defines the facets, normalized fitting, and the uninitialized,
    pending, and fitted states.

    Attributes
    ----------
    bounds : Box
        Declared design domain. Its bounds are hard limits of membership.
    vertices : FloatArray or None, default=None
        Hull vertices, one per row, inside ``bounds``. ``None`` for an unfitted region.
    equations : FloatArray or None, default=None
        Finite facet equations of shape ``(n_facets, dimension + 1)``, in SciPy's convention
        ``normal @ x + offset <= 0``. ``None`` for an unfitted region.
    volume : float or None, default=None
        Finite nonnegative physical volume of the fitted hull; :meth:`fit` stores a positive
        value. ``None`` for an unfitted region, and for a fitted hull whose physical volume
        underflows to zero or overflows.
    definition : RegionDefinition or None, default=None
        Retained evidence. ``None`` before the region holds evidence.
    sampling_box_slack : float, default=0.0
        Fraction in [0, 1] that interpolates the proposal box from the tight inside-evidence
        box (0) to the relaxed evidence box (1) of
        :func:`~designoptpy.core.geometry.bounding_boxes`. Without evidence, 1 gives
        ``bounds``. It changes proposals, not membership.
    normalize_variables : bool, default=False
        Fit the hull in unit coordinates of ``bounds`` (normalized fitting).
    normalize_growth_direction : bool, default=False
        Scale the vertex-to-center growth directions by the domain widths before normalizing
        them.
    sampling_bounds : Box or None, default=None
        Pending box of an unfitted region, inside ``bounds``. ``None`` leaves an unfitted region
        uninitialized.
    classification_tolerance : float or None, default=None
        Nonnegative finite acceptance tolerance of the facet residuals, in stored
        projection units. ``None`` derives it from the local rounding error. A positive value
        makes the geometry comparisons unavailable.
    trimming_options : PlanarTrimmingOptions, default=PlanarTrimmingOptions()
        Settings of the removal proposals of :meth:`propose_trimming`.
    compute_variant_score : bool, default=False
        False scores a row by its largest facet deficit. True scores the facet deficits with
        ``variant_score_policy``: by default, the negative geometric mean of the facet margins
        for an inside row, and the Euclidean norm of the positive deficits for an outside row.
        Labels do not change; only the ranking does.
    variant_score_policy : DeficitScoringPolicy or None, default=None
        Weights and scorers of the variant score, used only with ``compute_variant_score``.
        ``None`` selects ``DeficitScoringPolicy()``. A per-requirement weight vector needs one
        weight per facet.
    fast_trial_membership : bool, default=False
        False gives every trial of component trimming and component leanness the full trial
        update, so membership and availability are exact. True lets both searches first ask
        :meth:`shortcut_trial_membership` (see the module docstring). Tradeoff: on the
        ``component_hull_4d`` benchmark (component SSO of two 2-D hulls), the run is about 3.3
        times as fast with the same regions, but a search can report complete where full
        trials would report it incomplete, and leanness can select other cuts. It suits
        well-scaled hulls in few dimensions with many trimming passes. Keep it off when a
        complete-search signal must be exact.
    keep_only_defining_evidence : bool, default=False
        False keeps every earlier evidence row. True makes a full update
        (:meth:`update_candidate_space`, or :meth:`apply_trimming` without ``trial``) keep only
        the hull vertices, so later merges and fits work on a bounded row set; in an example
        of 30 updates with 200 rows each, an update took 5 ms instead of 32 ms. Tradeoff
        (solution quality): an earlier inside row that is not a vertex can no longer restrict
        or join a later fit, so facets can move, at rounding level for the same inside set and
        more after a mixed-label restriction. The relaxed box of a positive
        ``sampling_box_slack`` and :attr:`plot_envelope` then see no outside rows. Growth
        refits from the vertices in both settings.

    Raises
    ------
    TypeError
        A flag is not a Boolean, ``trimming_options`` is not ``PlanarTrimmingOptions``, or
        ``variant_score_policy`` is neither ``DeficitScoringPolicy`` nor ``None``.
    ValueError
        A field is outside its domain, ``vertices`` and ``equations`` are not given together,
        or ``volume`` is given without them.
    """

    bounds: Box
    vertices: FloatArray | None = None
    equations: FloatArray | None = None
    volume: float | None = None
    definition: RegionDefinition | None = None
    sampling_box_slack: float = 0.0
    normalize_variables: bool = False
    normalize_growth_direction: bool = False
    sampling_bounds: Box | None = None
    classification_tolerance: float | None = None
    trimming_options: PlanarTrimmingOptions = field(default_factory=PlanarTrimmingOptions)
    compute_variant_score: bool = False
    variant_score_policy: DeficitScoringPolicy | None = None
    fast_trial_membership: bool = False
    keep_only_defining_evidence: bool = False
    # Sampling box of the evidence, filled at the first read. The region is immutable.
    _sampling_box_cache: Box | None = field(default=None, init=False, repr=False, compare=False)
    _classification_hull: ConvexPolytope | None = field(
        init=False,
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        """Validate the fields and prepare the classification polytope of a fitted hull."""
        _validate_region_fields(self.bounds, self.definition)
        if self.classification_tolerance is not None and (
            isinstance(self.classification_tolerance, bool)
            or not np.isfinite(self.classification_tolerance)
            or self.classification_tolerance < 0
        ):
            raise ValueError("classification_tolerance must be finite and nonnegative or None")
        if not isinstance(self.trimming_options, PlanarTrimmingOptions):
            raise TypeError("trimming_options must be PlanarTrimmingOptions")
        if self.sampling_bounds is not None:
            _validate_contained_box(self.bounds, self.sampling_bounds, "sampling_bounds")
        if not 0 <= self.sampling_box_slack <= 1:
            raise ValueError("sampling_box_slack must lie in [0, 1]")
        normalize_variables = _strict_logical(self.normalize_variables, "normalize_variables")
        normalize_growth = _strict_logical(
            self.normalize_growth_direction,
            "normalize_growth_direction",
        )
        object.__setattr__(self, "normalize_variables", normalize_variables)
        object.__setattr__(self, "normalize_growth_direction", normalize_growth)
        object.__setattr__(
            self,
            "compute_variant_score",
            _strict_logical(self.compute_variant_score, "compute_variant_score"),
        )
        object.__setattr__(
            self,
            "fast_trial_membership",
            _strict_logical(self.fast_trial_membership, "fast_trial_membership"),
        )
        object.__setattr__(
            self,
            "keep_only_defining_evidence",
            _strict_logical(self.keep_only_defining_evidence, "keep_only_defining_evidence"),
        )
        if self.variant_score_policy is not None and not isinstance(
            self.variant_score_policy, DeficitScoringPolicy
        ):
            raise TypeError("variant_score_policy must be DeficitScoringPolicy or None")
        if self.vertices is None or self.equations is None:
            if not (self.vertices is None and self.equations is None and self.volume is None):
                raise ValueError(
                    "vertices and equations must be supplied together, and only with a volume"
                )
            ImmutableArrayRecord.__post_init__(self)
            return
        vertices = _points(self.vertices, self.bounds.dimension, "vertices")
        equations = as_float_array(self.equations, name="equations")
        if equations.ndim != 2 or equations.shape[1] != self.bounds.dimension + 1:
            raise ValueError("equations must have dimension + 1 columns")
        if not np.isfinite(equations).all():
            raise ValueError("equations must be finite")
        if self.volume is not None and (not np.isfinite(self.volume) or self.volume < 0):
            raise ValueError("volume must be finite and nonnegative, or None when unavailable")
        if not vertices.shape[0]:
            raise ValueError("vertices must contain at least one hull vertex")
        if np.any(vertices < self.bounds.lower) or np.any(vertices > self.bounds.upper):
            raise ValueError("vertices must lie inside candidate-region bounds")
        # The d vertices with the largest projections on a facet normal lie on that facet.
        # Argsort lists them in increasing projection; classification measures from the first.
        relative_vertices = vertices - vertices[0]
        reference_indices = np.argsort(relative_vertices @ equations[:, :-1].T, axis=0)[
            -self.bounds.dimension :, :
        ].T
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "equations", equations)
        # Classification reads only the facets of this polytope, never its measure. An
        # unavailable volume therefore passes 0.0, which the polytope requires; the region
        # reports its measure from ``volume`` only.
        object.__setattr__(
            self,
            "_classification_hull",
            ConvexPolytope(
                vertices,
                reference_indices,
                equations,
                0.0 if self.volume is None else float(self.volume),
            ),
        )

        ImmutableArrayRecord.__post_init__(self)

    @classmethod
    def fit(
        cls,
        bounds: Box,
        samples: ArrayLike,
        is_inside: ArrayLike,
        *,
        sampling_box_slack: float = 0.0,
        trimming_options: PlanarTrimmingOptions | None = None,
        classification_tolerance: float | None = None,
        normalize_variables: bool = False,
        normalize_growth_direction: bool = False,
        compute_variant_score: bool = False,
        variant_score_policy: DeficitScoringPolicy | None = None,
        fast_trial_membership: bool = False,
        keep_only_defining_evidence: bool = False,
    ) -> ConvexHullRegion:
        """Fit a full-dimensional convex hull to the rows labeled inside.

        The keyword fields are those of the class, with the same defaults;
        ``trimming_options=None`` selects ``PlanarTrimmingOptions()``.

        Parameters
        ----------
        bounds : Box
            Declared design domain.
        samples : array_like, shape (n_samples, dimension)
            Finite evidence rows inside ``bounds``. The region keeps every row as evidence.
        is_inside : array_like, shape (n_samples,)
            Binary label of each row.

        Returns
        -------
        ConvexHullRegion
            Fitted hull. Its ``volume`` is ``None`` when the physical volume underflows to zero
            or overflows; the membership is still available.

        Raises
        ------
        ValueError
            A row lies outside ``bounds``, the labels are not one binary entry per row, or
            fewer than ``dimension + 1`` rows are inside.
        GeometryUnavailableError
            Status ``arithmetic-unavailable``: with ``normalize_variables=True``, a physical
            facet coefficient is not finite or underflows to zero, which would change the
            membership. Status ``hull-consistency``: Qhull fails, or the facets disagree with
            the inside rows by more than the rounding allowance of
            :class:`~designoptpy.core.geometry.ConvexPolytope`, in the fit coordinates or in
            the stored physical coordinates.

        Notes
        -----
        Normalized fitting multiplies the unit hull volume by the domain measure with
        :func:`~designoptpy.core.geometry.box_measure`, which has no intermediate overflow. On
        ``[0, 1e155]**2``, the side-length product ``1e310`` overflows, but a hull area of
        ``5e299`` is stored.

        For nearly degenerate evidence, the Qhull rounding error can exceed the allowance of
        the consistency check. The same allowance decides default membership, so the fit does
        not relax it. It reports the hull as unavailable instead of the evidence as invalid.
        """
        points = _points(samples, bounds.dimension)
        labels = _binary_labels(is_inside, points.shape[0])
        if labels.shape != (points.shape[0],):
            raise ValueError("is_inside must have one entry per sample")
        if np.any(points < bounds.lower) or np.any(points > bounds.upper):
            raise ValueError("definition samples must lie inside candidate-region bounds")
        selected = points[labels]
        if selected.shape[0] <= bounds.dimension:
            raise ValueError("a full-dimensional convex hull needs at least dimension + 1 points")
        hull_points = bounds.unit_coordinates(selected) if normalize_variables else selected
        # The facets must agree with the points within a rounding allowance. convex_hull checks
        # this in the fit coordinates, and the constructor checks the stored physical facets.
        # A failure means that floating-point Qhull facets are unavailable for valid evidence.
        try:
            hull = convex_hull(hull_points)
            equations = hull.equations
            volume = hull.measure
            if normalize_variables:
                scale = np.where(bounds.lengths > 0, bounds.lengths, 1.0)
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    normal = equations[:, :-1] / scale
                    physical_equations = np.column_stack(
                        (normal, equations[:, -1] - normal @ bounds.lower)
                    )
                # box_measure multiplies binary fractions and adds exponents, so the side
                # lengths cannot overflow before the product is final. It returns +inf for a
                # product above the float64 range; Box.measure would raise ValueError instead.
                volume = box_measure(bounds, factor=hull.measure)
                # A facet coefficient that underflows to zero would change membership.
                if not np.all(np.isfinite(physical_equations)) or np.any(
                    (equations[:, :-1] != 0.0) & (normal == 0.0)
                ):
                    raise GeometryUnavailableError(
                        "physical hull facet arithmetic is outside the floating-point range",
                        status="arithmetic-unavailable",
                    )
                equations = physical_equations
            # A full-dimensional hull has a positive volume, so zero means underflow and a
            # value that is not finite means overflow. Only the measure is then unavailable.
            measured_volume = volume if volume > 0.0 and np.isfinite(volume) else None
            hull_vertices = np.unique(hull.facets)
            shape = np.zeros(points.shape[0], dtype=bool)
            shape[np.flatnonzero(labels)[hull_vertices]] = True
            return cls(
                bounds,
                selected[hull_vertices],
                equations,
                measured_volume,
                RegionDefinition(points, labels, shape),
                sampling_box_slack,
                normalize_variables,
                normalize_growth_direction,
                classification_tolerance=classification_tolerance,
                trimming_options=PlanarTrimmingOptions()
                if trimming_options is None
                else trimming_options,
                compute_variant_score=compute_variant_score,
                variant_score_policy=variant_score_policy,
                fast_trial_membership=fast_trial_membership,
                keep_only_defining_evidence=keep_only_defining_evidence,
            )
        except HullConsistencyError as error:
            raise GeometryUnavailableError(
                "hull facets disagree with the inside evidence beyond the rounding allowance",
                status="hull-consistency",
            ) from error

    @property
    def sampling_box(self) -> Box:
        """Proposal box: the evidence boxes interpolated by ``sampling_box_slack``.

        A fitted hull interpolates from the tight inside-evidence box to the relaxed evidence
        box, both clipped to ``bounds``; without evidence, from the vertex box to ``bounds``.
        An unfitted region returns ``sampling_bounds``, or ``bounds`` when it is uninitialized.
        """
        if self.vertices is None:
            return self.bounds if self.sampling_bounds is None else self.sampling_bounds
        if self._sampling_box_cache is None:
            # The evidence boxes scan every evidence row, so they are computed once per region.
            if self.definition is not None:
                active, relaxed = _definition_boxes(self.definition, self.bounds)
            else:
                active = Box(np.min(self.vertices, axis=0), np.max(self.vertices, axis=0))
                relaxed = self.bounds
            slack = self.sampling_box_slack
            object.__setattr__(
                self,
                "_sampling_box_cache",
                Box(
                    active.lower * (1 - slack) + relaxed.lower * slack,
                    active.upper * (1 - slack) + relaxed.upper * slack,
                ),
            )
        assert self._sampling_box_cache is not None
        return self._sampling_box_cache

    @property
    def membership_box(self) -> Box:
        """Box with every accepted point: ``bounds`` when fitted, else :attr:`sampling_box`.

        Near a sharp vertex, the classification tolerance accepts points far outside the vertex
        box. For the triangle (0, 0), (1, 0.01), (1, -0.01) with tolerance 1e-3, the hull
        accepts (-0.05, 0), 50 times the tolerance outside. Only ``bounds`` therefore contains
        every accepted point of a fitted hull.
        """
        return self.sampling_box if self.equations is None else self.bounds

    @property
    def plot_envelope(self) -> Box:
        """Plotting box: the relaxed evidence box of a fitted hull, else :attr:`sampling_box`.

        A fitted hull without evidence returns ``bounds``. The hull vertices are inside
        evidence, so the relaxed box contains the hull and reaches to the nearest outside
        evidence. Points that only the classification tolerance accepts (see
        :attr:`membership_box`) can lie outside it and do not show in a plot.
        """
        if self.equations is None:
            return self.sampling_box
        if self.definition is None:
            return self.bounds
        _, relaxed = _definition_boxes(self.definition, self.bounds)
        return relaxed

    @property
    def measure(self) -> float | None:
        """Exact measure of the region, or ``None`` when it is unavailable.

        A fitted hull gives its ``volume``. A pending region gives the measure of its box, zero
        for a flat box. An uninitialized region gives ``None``.
        """
        if self.vertices is None and self.sampling_bounds is not None:
            return self.sampling_bounds.measure
        return self.volume

    @property
    def active_design(self) -> FloatArray:
        """Evidence rows labeled inside, shape ``(n_active, dimension)``; empty without evidence."""
        if self.definition is None:
            return np.empty((0, self.bounds.dimension), dtype=float)
        return self.definition.samples[self.definition.is_inside]

    def generated(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike | None = None,
    ) -> ConvexHullRegion:
        """Return a new hull fitted to ``samples`` with the configuration of this region.

        ``is_inside`` holds one binary label per row; ``None`` labels every row inside. The
        earlier evidence is not kept. Errors are those of :meth:`fit`.
        """

        points = _points(samples, self.bounds.dimension)
        return type(self).fit(
            self.bounds,
            points,
            np.ones(points.shape[0], dtype=bool) if is_inside is None else is_inside,
            sampling_box_slack=self.sampling_box_slack,
            trimming_options=self.trimming_options,
            normalize_variables=self.normalize_variables,
            normalize_growth_direction=self.normalize_growth_direction,
            classification_tolerance=self.classification_tolerance,
            compute_variant_score=self.compute_variant_score,
            variant_score_policy=self.variant_score_policy,
            fast_trial_membership=self.fast_trial_membership,
            keep_only_defining_evidence=self.keep_only_defining_evidence,
        )

    def _with_defining_evidence(self) -> ConvexHullRegion:
        """Return this region with only its vertex rows as evidence when the option asks for it.

        The vertex rows are the shape rows of :meth:`fit`, in their stored order. The region
        is returned unchanged when ``keep_only_defining_evidence`` is false or it has no
        evidence.
        """
        definition = self.definition
        if (
            not self.keep_only_defining_evidence
            or definition is None
            or definition.is_shape is None
        ):
            return self
        keep = definition.is_shape
        return replace(
            self,
            definition=RegionDefinition(
                definition.samples[keep], definition.is_inside[keep], keep[keep]
            ),
        )

    def _with_pending_box_evidence(self) -> ConvexHullRegion:
        """Return a pending region with its ``2**dimension`` box corners as inside evidence.

        A flat box adds no corners, because it has no full-dimensional hull. Other regions,
        and a pending region that already holds evidence, are returned unchanged.

        Raises
        ------
        GeometryUnavailableError
            Status ``work-limit``: the box has more than 100,000 corners (more than 16
            coordinates).
        """
        box = self.sampling_bounds
        if self.vertices is not None or self.definition is not None or box is None:
            return self
        if np.any(box.lengths == 0):
            return self
        if 2**box.dimension > _MAXIMUM_BOX_CORNERS:
            raise GeometryUnavailableError(
                "a pending hull box needs 2**dimension corner points, "
                "which exceeds the fixed limit of 100,000",
                status="work-limit",
            )
        corners = np.asarray(list(product(*zip(box.lower, box.upper, strict=True))), dtype=float)
        return replace(
            self, definition=RegionDefinition(corners, np.ones(corners.shape[0], dtype=bool))
        )

    def update_candidate_space(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike | None = None,
        trimming_information: object | None = None,
    ) -> ConvexHullRegion:
        """Return a new hull fitted to the merged evidence.

        New labels override old labels at repeated rows. When the new rows have both labels,
        a hull fitted to the new inside rows restricts the prior inside evidence. A pending
        box adds its corners as prior inside evidence.

        Parameters
        ----------
        samples : array_like
            New finite rows, one column per coordinate.
        is_inside : array_like or None, default=None
            One binary label per row. ``None`` labels every row inside.
        trimming_information : object or None, default=None
            Ignored. The labels decide the fit.

        Returns
        -------
        ConvexHullRegion
            New region with the configuration of this region.

        Raises
        ------
        GeometryUnavailableError
            Status ``work-limit``: the pending box has more than 100,000 corners. Other
            statuses as for :meth:`fit`.
        ValueError
            As for :meth:`fit`.
        """

        del trimming_information
        points, labels = _merge_labeled_evidence(
            self._with_pending_box_evidence(), samples, is_inside
        )
        return self.generated(points, labels)._with_defining_evidence()

    def _fitted_membership(
        self, samples: FloatArray, is_inside: BoolArray, queries: FloatArray
    ) -> BoolArray:
        """Return the membership of ``queries`` in the hull fitted to the labeled ``samples``.

        The evidence merge uses this test to restrict prior inside evidence. Errors are those
        of :meth:`generated` and :meth:`classify`.
        """
        return _inside_labels(self.generated(samples, is_inside), queries)

    def classify(self, samples: ArrayLike) -> RegionClassification:
        """Classify rows by their facet deficits and the bounds of the domain.

        A facet deficit is the facet residual minus the classification tolerance. A row is a
        member when every deficit is zero or negative and the row lies in ``bounds``. The score
        is the larger of the hull score and the box score of ``bounds``. The hull score is the
        largest deficit, or the score of ``variant_score_policy`` with
        ``compute_variant_score``. An unfitted region classifies by :attr:`sampling_box`.

        Parameters
        ----------
        samples : array_like
            Finite rows, one column per coordinate.

        Returns
        -------
        RegionClassification
            Labels and scores. The deficits are in stored projection units, so a score is
            not necessarily a physical distance.
        """
        points = _points(samples, self.bounds.dimension)
        if self.equations is None:
            return RegionClassification(*self.sampling_box.classify(points))
        if self._classification_hull is None:
            raise RuntimeError("initialized hull is missing classification geometry")
        if self.compute_variant_score:
            policy = (
                DeficitScoringPolicy()
                if self.variant_score_policy is None
                else self.variant_score_policy
            )
            is_inside, score = policy.score(
                self._classification_hull.facet_deficits(
                    points, tolerance=self.classification_tolerance
                )
            )
        else:
            is_inside, score = self._classification_hull.classify(
                points, tolerance=self.classification_tolerance
            )
        bounds_inside, bounds_score = self.bounds.classify(points)
        return RegionClassification(is_inside & bounds_inside, np.maximum(score, bounds_score))

    def contains(self, samples: ArrayLike) -> BoolArray:
        """Return ``classify(samples).is_inside`` without computing the scores.

        The method tests the facets only on the rows inside ``bounds``. Errors that only the
        scores raise therefore do not occur: the score-range error of
        :meth:`~designoptpy.core.geometry.Box.classify` for a row far outside ``bounds``, and
        the errors of ``variant_score_policy``.

        Returns
        -------
        BoolArray, shape (n_samples,)
            True for a member row.

        Raises
        ------
        ValueError
            The samples are not a finite matrix with one column per coordinate, or a facet
            projection or its rounding allowance is not finite.
        """
        points = _points(samples, self.bounds.dimension)
        if self.equations is None:
            return self.sampling_box.contains(points)
        if self._classification_hull is None:
            raise RuntimeError("initialized hull is missing classification geometry")
        inside = self.bounds.contains(points)
        if np.any(inside):
            deficits = self._classification_hull.facet_deficits(
                points[inside], tolerance=self.classification_tolerance
            )
            inside[inside] = np.all(deficits <= 0.0, axis=1)
        return inside

    def initialize_from_box(self, initial_box: Box) -> ConvexHullRegion:
        """Return a new pending region that is exactly ``initial_box`` (see the module docstring).

        ``initial_box`` lies inside ``bounds`` and can have zero-width coordinates, such as a
        point seed. The result keeps the configuration and drops the hull and the evidence.

        Raises
        ------
        ValueError
            ``initial_box`` has another dimension or extends outside ``bounds``.

        Notes
        -----
        A flat box has no full-dimensional hull. The pending form represents every box, flat or
        not, with its exact membership and measure, and it defers the ``2**dimension`` corner
        enumeration to the first fit.
        """
        _validate_contained_box(self.bounds, initial_box, "initial_box")
        return replace(
            self,
            vertices=None,
            equations=None,
            volume=None,
            definition=None,
            sampling_bounds=initial_box,
        )

    def propose_trimming(
        self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
    ) -> tuple[BoolArray, tuple[object, ...]]:
        """Return planar removal proposals for one rejected row, with :attr:`trimming_options`.

        The inputs and outputs are those of
        :meth:`~designoptpy.sso.regions.base.TrimmableCandidateRegion.propose_trimming`, and
        :func:`~designoptpy.sso.regions.planar.planar_trimming_candidates` computes the
        proposals. The plane descriptions do not become hull facets.
        """
        return planar_trimming_candidates(
            samples,
            remove_index,
            is_keep,
            reference_designs=self.trimming_options.reference_designs,
            trimming_slack=self.trimming_options.trimming_slack,
            consider_only_keep_in_slack=self.trimming_options.consider_only_keep_in_slack,
            normalize_variables=self.trimming_options.normalize_variables,
            tolerance=self.trimming_options.tolerance,
            maximum_candidates=self.trimming_options.maximum_candidates,
        )

    def apply_trimming(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike,
        information: Sequence[object],
        *,
        trial: bool = False,
    ) -> ConvexHullRegion:
        """Return a new hull refitted to the merged evidence after the selected removals.

        The merge is that of :meth:`update_candidate_space`. Before each fit, a rank test (see
        the module docstring) checks the rows of that fit: the new inside rows of a mixed-label
        update or of a region without evidence, then the merged inside rows. The test runs
        before Qhull, so a Qhull or consistency failure on rows that pass it stays an
        unavailable fit.

        Parameters
        ----------
        samples : array_like
            Local component rows that refresh the evidence.
        is_inside : array_like
            Membership labels after the selected removals.
        information : sequence of object
            Ignored. The labels decide the fit.
        trial : bool, default=False
            A hull fit has no cheaper trial form, so the hull does not depend on ``trial``. Only
            with ``keep_only_defining_evidence`` does a full update keep fewer evidence rows.

        Returns
        -------
        ConvexHullRegion
            New region with the configuration of this region.

        Raises
        ------
        RankDeficientEvidenceError
            The rows of a fit fail the rank test.
        GeometryUnavailableError
            Status ``work-limit``: the pending box has more than 100,000 corners. Other
            statuses as for :meth:`fit`.
        """
        points = _points(samples, self.bounds.dimension)
        labels = _binary_labels(is_inside, points.shape[0])
        fit_scale = (
            self.bounds.lengths if self.normalize_variables else np.ones(self.bounds.dimension)
        )
        prior = self._with_pending_box_evidence()
        # Mixed labels make the merge fit a hull to the new inside rows alone. Check those rows
        # first, so that a rank-deficient fit is reported as such and not as a Qhull failure.
        needs_fresh_fit = prior.definition is None or (np.any(labels) and np.any(~labels))
        if needs_fresh_fit and not _spans_every_coordinate(points[labels], fit_scale):
            raise RankDeficientEvidenceError("hull trimming needs full-dimensional inside evidence")
        points, labels = _merge_labeled_evidence(prior, points, labels)
        if not _spans_every_coordinate(points[labels], fit_scale):
            raise RankDeficientEvidenceError("hull trimming needs full-dimensional inside evidence")
        result = self.generated(points, labels)
        # A trial only ranks a proposal, and its membership does not depend on the evidence.
        return result if trial else result._with_defining_evidence()

    def trial_membership(self, samples: ArrayLike, is_inside: ArrayLike) -> BoolArray | None:
        """Return the membership of each trial row in ``apply_trimming(..., trial=True)``.

        The method runs the full trial update, so the membership and its availability are
        those of the full trial. The result depends only on this region, the rows, and the
        labels.

        Parameters
        ----------
        samples : array_like, shape (n_samples, dimension)
            Finite local trial rows.
        is_inside : array_like, shape (n_samples,)
            Binary trial labels. Later repeated rows override earlier rows.

        Returns
        -------
        BoolArray or None
            Membership of each trial row. ``None`` for a subclass, which can change the fit,
            and when the trial fails the rank test or its geometry is unavailable. The caller
            then builds the trial region, which raises the error.

        Raises
        ------
        ValueError
            The rows or the labels are invalid.
        """
        if type(self) is not ConvexHullRegion:
            return None
        points = _points(samples, self.bounds.dimension)
        labels = _binary_labels(is_inside, points.shape[0])
        try:
            return _inside_labels(self.apply_trimming(points, labels, (), trial=True), points)
        except (TrimmingGeometryUnavailableError, GeometryUnavailableError):
            # The caller's full trial raises the same error and records its reason.
            return None

    def shortcut_trial_membership(
        self, samples: ArrayLike, is_inside: ArrayLike
    ) -> BoolArray | None:
        """Return a trial membership from a shortcut, or ``None`` when no shortcut applies.

        The method works only with ``fast_trial_membership=True``. It tries the guarded
        shortcut and then the single-fit shortcut (see the module docstring). Component
        trimming asks it before :meth:`trial_membership`. Component leanness asks it for each
        trial of a leanness proposal, counts each answer in
        ``ComponentIterationRecord.leanness_shortcut_trials``, and builds the full update when
        it gives ``None``. A leanness search can then report complete where full trials would
        report it incomplete, and its safe set can hold a proposal whose full update is
        unavailable.

        Parameters
        ----------
        samples : array_like, shape (n_samples, dimension)
            Finite local trial rows.
        is_inside : array_like, shape (n_samples,)
            Binary trial labels. Later repeated rows override earlier rows.

        Returns
        -------
        BoolArray or None
            Membership of each trial row in the trial region. ``None`` when
            ``fast_trial_membership`` is false, for a subclass, when no shortcut applies, when
            the rows fail a rank test of the full trial, and when the single fit is
            unavailable.

        Raises
        ------
        ValueError
            The rows or the labels are invalid.

        Notes
        -----
        The guarded shortcut applies only to an automatic or zero ``classification_tolerance``,
        no variant score, at most three coordinates, mixed labels, and rows in the domain. Its
        guard implies that both rank tests of the full trial pass, so it never decides a
        rank-deficient trial. The single-fit shortcut applies the two rank tests of the full
        trial to the same rows, so it does not decide such a trial either. Without prior
        evidence, a full trial has no restriction fit to skip, so the single-fit shortcut does
        not apply.

        A skipped preliminary fit can fail in Qhull, or in three coordinates fail the hull
        consistency check, while the shortcut succeeds. A selected proposal still receives the
        full update; component trimming records its failure and raises ``ValueError`` when the
        full update gives another membership than the shortcut. Component trimming counts the
        trials that a shortcut decided in ``ComponentTrimResult.shortcut_trials``.
        """
        if not self.fast_trial_membership or type(self) is not ConvexHullRegion:
            return None
        points = _points(samples, self.bounds.dimension)
        labels = _binary_labels(is_inside, points.shape[0])
        if self._guard_proves_trial_labels(points, labels):
            return labels.copy()
        try:
            return self._single_fit_trial_membership(points, labels)
        except GeometryUnavailableError:
            # The full trial of trial_membership then runs and records its own result.
            return None

    def _guard_proves_trial_labels(self, points: FloatArray, labels: BoolArray) -> bool:
        """Return whether :func:`_removed_rows_leave_kept_hull` proves the validated trial labels.

        The method returns False without a test when a guard of the guarded shortcut fails
        (see :meth:`shortcut_trial_membership`), because each such case can change the fit or
        make it raise.

        Notes
        -----
        ``E`` bounds the distance between two domain points in the fit coordinates:
        ``2 * sqrt(d)`` in unit coordinates, and twice the norm of the largest absolute bound
        of each coordinate otherwise. The trial fits hold at most the trial rows, the
        definition rows, and the ``2**d`` corners of a pending box. A zero tolerance accepts
        fewer points than the automatic one, so the proof holds for it too.
        """
        tolerance = self.classification_tolerance
        dimension = self.bounds.dimension
        if self.compute_variant_score or (tolerance is not None and tolerance != 0.0):
            return False
        if dimension > 3 or not np.any(labels) or np.all(labels):
            return False
        if not np.all(self.bounds.contains(points)):
            # The trial fit raises the error for such a row.
            return False
        if self.normalize_variables:
            fit_points = self.bounds.unit_coordinates(points)
            scale = 2.0 * float(np.sqrt(dimension))
        else:
            fit_points = points
            largest = np.maximum(np.abs(self.bounds.lower), np.abs(self.bounds.upper))
            scale = 2.0 * float(np.linalg.norm(largest))
        definition_rows = 0 if self.definition is None else self.definition.samples.shape[0]
        trial_rows = points.shape[0] + definition_rows + 2**dimension
        return _removed_rows_leave_kept_hull(
            fit_points[labels], fit_points[~labels], scale, trial_rows
        )

    def _single_fit_trial_membership(
        self, points: FloatArray, labels: BoolArray
    ) -> BoolArray | None:
        """Return the trial membership from one hull fit when the merge adds no prior row.

        Every prior inside row must occur in the validated trial rows. The merged inside
        evidence is then the unique new inside coordinates, and the method applies both rank
        tests of the full trial: to the new inside rows with their repeats, and to the unique
        inside coordinates.

        Returns
        -------
        BoolArray or None
            Membership of each trial row. ``None`` when the labels are not mixed, a row lies
            outside the domain, there is no prior evidence, a prior inside row is missing, or a
            rank test fails.

        Raises
        ------
        GeometryUnavailableError
            The single fit is unavailable, with a status of :meth:`fit`.
        """
        if not np.any(labels) or not np.any(~labels) or not np.all(self.bounds.contains(points)):
            return None
        prior = self._with_pending_box_evidence()
        if prior.definition is None or prior.definition.samples.shape[0] == 0:
            # Without prior evidence, the full trial is one fit already: no shortcut applies.
            return None
        _, last = np.unique(points[::-1], axis=0, return_index=True)
        # Every prior inside row occurs in the trial rows exactly when adding those rows adds no
        # unique row. np.unique compares rows numerically, as ``points == row`` does.
        prior_inside = prior.definition.samples[prior.definition.is_inside]
        if np.unique(np.vstack((points, prior_inside)), axis=0).shape[0] != last.size:
            return None
        indices = points.shape[0] - 1 - last
        merged_points, merged_labels = points[indices], labels[indices]
        fit_scale = (
            self.bounds.lengths if self.normalize_variables else np.ones(self.bounds.dimension)
        )
        # The full trial rejects rows that fail either rank test, so the shortcut must not
        # give them a membership.
        if not _spans_every_coordinate(points[labels], fit_scale):
            return None
        if not _spans_every_coordinate(merged_points[merged_labels], fit_scale):
            return None
        return _inside_labels(self.generated(merged_points, merged_labels), points)

    def expanded(self, growth_rate: float) -> ConvexHullRegion:
        """Return a grown region: vertices moved outward and refitted, or a grown pending box.

        Each vertex moves away from the vertex centroid, in unit coordinates of ``bounds``, and
        stops at the first domain face. The new hull is fitted to the original and the moved
        vertices only, so it contains the prior hull. It keeps the class and the configuration
        of this region. A pending box moves each face outward by
        ``growth_rate`` times the domain width, clipped to the domain
        (:func:`~designoptpy.core.geometry.grow_box`), and stays pending without a corner fit.
        An uninitialized region is the whole domain and is returned unchanged.

        Parameters
        ----------
        growth_rate : float
            Finite nonnegative step along each unit vertex direction, in unit coordinates, or
            the face growth of a pending box as a fraction of the domain widths.

        Raises
        ------
        GeometryUnavailableError
            The refitted hull is unavailable, with a status of :meth:`fit`.
        ValueError
            ``growth_rate`` is negative or not finite.

        Notes
        -----
        ``normalize_growth_direction`` selects unit or physical displacements for the vertex
        directions. The positions and the clipping use unit coordinates in both cases.
        """
        if not np.isfinite(growth_rate) or growth_rate < 0:
            raise ValueError("growth_rate must be nonnegative and finite")
        if self.vertices is None:
            if self.sampling_bounds is None:
                # An uninitialized region is the whole domain, which cannot grow.
                return self
            return replace(
                self, sampling_bounds=grow_box(self.sampling_box, self.bounds, growth_rate)
            )
        coordinates = self.bounds.unit_coordinates(self.vertices)
        center_unit = np.mean(coordinates, axis=0)
        if self.normalize_growth_direction:
            unit = unit_directions(coordinates - center_unit)
        else:
            center = self.bounds.interpolate(center_unit[None, :])[0]
            unit = unit_directions(self.vertices - center)
        steps = face_limited_steps(coordinates, unit, growth_rate)
        expanded = self.bounds.interpolate(np.clip(coordinates + steps[:, None] * unit, 0.0, 1.0))
        expanded = np.unique(np.vstack((self.vertices, expanded)), axis=0)
        return type(self).fit(
            self.bounds,
            expanded,
            np.ones(expanded.shape[0], dtype=bool),
            sampling_box_slack=self.sampling_box_slack,
            trimming_options=self.trimming_options,
            normalize_variables=self.normalize_variables,
            normalize_growth_direction=self.normalize_growth_direction,
            classification_tolerance=self.classification_tolerance,
            compute_variant_score=self.compute_variant_score,
            variant_score_policy=self.variant_score_policy,
            fast_trial_membership=self.fast_trial_membership,
            keep_only_defining_evidence=self.keep_only_defining_evidence,
        )
