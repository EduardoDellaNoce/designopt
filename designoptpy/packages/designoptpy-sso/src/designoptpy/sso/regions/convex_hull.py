# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Represent candidate regions with convex hull vertices and facet equations.

The hull fits retained inside samples. Classification checks each facet and the outer design bounds.
Each facet equation defines a half-space. Their intersection contains the hull.
Optional unit-domain fitting improves scaling before equations return to physical coordinates.
A hull initialized from a box is pending. It is that box until the first evidence arrives.
Its first fit uses the box corners as prior inside evidence.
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
"""Largest number of box corners that the first fit of a pending hull enumerates.

A box in d coordinates has 2**d corners, so the limit admits at most 16 coordinates.
"""


def _spans_every_coordinate(rows: FloatArray, scale: FloatArray) -> bool:
    """Return whether rows can span a full-dimensional hull after division by ``scale``.

    A full-dimensional hull in d coordinates needs at least d + 1 rows whose differences from
    the first row have rank d. ``scale`` holds the fit coordinate widths, so the rank test uses
    the coordinates of the hull fit.

    Parameters
    ----------
    rows : FloatArray, shape (n_rows, d)
        Finite candidate hull rows.
    scale : FloatArray, shape (d,)
        Positive coordinate widths of the fit.

    Returns
    -------
    bool
        True when ``n_rows > d`` and the scaled differences have numerical rank d. For one
        coordinate, rank 1 means two distinct values. For more coordinates, the rank counts
        the singular values above the default tolerance of :func:`numpy.linalg.matrix_rank`,
        ``max(n_rows, d) * eps * largest singular value``.

    Raises
    ------
    GeometryUnavailableError
        Status ``arithmetic-unavailable``: a coordinate width, the interval length of one
        coordinate, a scaled difference, or a singular value is not finite. Finite rows can
        overflow there, for example ten copies of ``8e307`` in one column. A false result
        would then call representable evidence rank-deficient, so the rank is reported as
        unavailable instead.

    Notes
    -----
    The one-coordinate test compares the smallest and the largest value. For a finite
    interval length it gives the same answer as the singular-value test, because the offsets
    then have one singular value, which is positive exactly when two values differ. It needs
    no singular value, so repeated rows cannot overflow it. The interval length itself can
    overflow, for example on ``[-1e308, 0, 1e308]``; the test then reports unavailable
    arithmetic, because the fit uses that length. The DesignOptRs hull uses the same endpoint
    test.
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
    """Return whether a separation test shows that a hull trial keeps exactly its inside labels.

    The test rests on an assumed bound on facet errors (see Notes). The function fits the
    facets of the kept rows once. It uses each unit facet normal, turned away from the mean of
    the kept rows, as a separating direction. It returns True when the mean lies far enough
    inside every support plane and every removed row lies beyond one support plane by more
    than a rounding band. It returns False in every other case, also when the fit of the kept
    rows fails.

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

    Returns
    -------
    bool
        True when the proof below applies to these rows.

    Notes
    -----
    The shortcut applies only when the guards below hold. Under the stated assumption, they prove
    its result. Notation, all in the fit coordinates: ``K`` holds the kept rows, ``P`` is their
    exact hull, and ``c`` is their mean. For a unit facet normal ``n`` of ``P``, the support value
    ``h(n)`` is the largest ``(k - c) @ n`` over ``K``. The inradius ``R`` is the smallest ``h(n)``,
    so the ball of radius ``R`` around ``c`` lies in ``P``. The radius ``D`` is the largest distance
    from ``c`` to a kept row. The gap of a removed row ``r`` is the largest ``(r - c) @ n - h(n)``,
    and the distance from ``r`` to ``P`` is at least this gap. A support plane holds every kept row
    whatever the accuracy of its normal, so a positive gap always proves that the row lies outside
    the exact hull.

    Assumption: the membership of a hull fit of a row set ``Q`` lies within the exact facets of
    the hull of ``Q``, each moved outward by at most ``T = 1024 * eps * E``. ``T`` holds the
    automatic classification tolerance (at most ``max(10, d + 2) * eps * E`` for ``d``
    coordinates), the rounding of the
    coordinate differences, and the rounding of the facet normals over the distance ``E``.
    Hull fitting gives no certified bound, so this is a numerical allowance, not a proved
    bound.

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

    Facet rows follow SciPy's ``normal @ point + offset <= 0`` convention.
    ``vertices/equations=None`` together denote an unfitted region, and its ``volume`` is then
    ``None`` too. An unfitted region with ``sampling_bounds`` is pending: it is that box. Its
    membership is the box, its measure is the box measure, and growth moves the box faces.
    Without ``sampling_bounds`` it is uninitialized: membership is the domain and the measure
    is unavailable. A fitted region has vertices and equations. Its ``volume`` is ``None`` when
    the physical volume is outside the floating-point range (see :meth:`fit`): the membership
    is then available, but the measure is not.
    When ``normalize_variables`` is true, fitting occurs in unit-domain
    coordinates but stored equations are transformed back to physical space.
    A convex hull is the smallest convex set containing its vertices.
    A facet is a flat boundary face. Its half-space contains all points on the retained side of its
    plane.

    Attributes
    ----------
    bounds : Box
        Read-only outer design bounds.
    vertices : FloatArray | None
        Hull vertex coordinates with one vertex per row.
    equations : FloatArray | None
        Hull half-space equations with shape ``(n_facets, dimension + 1)``.
    volume : float | None
        Positive finite physical volume of the fitted hull. ``None`` for an unfitted region,
        and for a fitted hull whose physical volume underflows to zero or overflows.
    definition : RegionDefinition | None
        Retained region data. ``None`` means the region has not been generated.
    sampling_box_slack : float
        Interpolation fraction in [0, 1], default zero. Zero uses tight inside
        evidence; one uses relaxed evidence. Without definition evidence, one
        uses outer bounds. This changes proposals, not fitted membership.
    normalize_variables : bool
        If true, fit the hull in unit-domain coordinates before transforming
        its facet equations back to physical design coordinates.
    normalize_growth_direction : bool
        If true, scale vertex-to-center directions by the design-domain widths
        before normalizing hull-growth directions.
    classification_tolerance : float | None
        Nonnegative acceptance tolerance in stored facet-projection units.
        None derives local roundoff. Projection scale depends on normal length;
        this is a physical distance only for a unit normal. Outer bounds remain
        hard. Copies retain this membership policy.
    sampling_bounds : Box | None
        Pending box before a hull exists. ``None`` uses the outer domain.
    trimming_options : PlanarTrimmingOptions
        Read-only validated removal-proposal settings owned by this region.
    compute_variant_score : bool
        If false, the default, the hull score is the largest facet deficit. If true, the
        facet deficits go to ``variant_score_policy``. By default, an inside row scores the
        negative geometric mean of its facet margins. An outside row scores the Euclidean norm
        of its positive facet deficits. Labels do not change; only the ranking does.
    variant_score_policy : DeficitScoringPolicy | None
        Weights and scorers of the variant score, used only when ``compute_variant_score`` is
        true. ``None``, the default, selects ``DeficitScoringPolicy()``, the default geometric
        mean and violation norm. A per-requirement weight vector needs one weight per facet.
    fast_trial_membership : bool
        Trial setting of component trimming and component leanness. If false, the default,
        every trial membership comes from the full trial update with two hull fits, so
        membership and availability are exact. If true, both searches first ask
        :meth:`shortcut_trial_membership`, which tries two shortcuts that skip part of that
        work. They are faster, but a search can then report complete when the full trials would
        make it incomplete, and leanness can select other cuts. That method states the tradeoff.
    keep_only_defining_evidence : bool
        If false, the default, a full update keeps every earlier evidence row. If true, a full
        update (:meth:`update_candidate_space`, or :meth:`apply_trimming` without ``trial``)
        keeps only the hull vertices, the rows that define the hull. The next merge and fit
        then work on a bounded row set; in an example of 30 updates with 200 rows each, an
        update took 5 ms instead of 32 ms. Tradeoff (solution quality): an earlier inside row
        that is not a vertex can no longer restrict or join a later fit, so facets can move,
        at rounding level for the same inside set and more after a mixed-label restriction;
        the relaxed box of a positive ``sampling_box_slack`` and :attr:`plot_envelope` see
        no outside rows. Growth refits from the vertices in both settings.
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
        """Validate constructor fields, normalize their values, and copy changeable data.

        No call-time inputs.

        The method reads the hull bounds, evidence, controls, tolerance, normalization flags,
        and optional vertices/equations/volume. Tolerance is nonnegative finite or None; slack
        lies in [0, 1]. Vertices and equations must be supplied together with matching
        dimensions, finite values, and bounded nonempty vertices. Their volume is a finite
        nonnegative number, or ``None`` for an unavailable measure. An unfitted region has no
        volume. The method prepares facet
        reference indices for stable relative-coordinate membership tests. An absent hull stays
        uninitialized; construction does not invent vertices.

        Returns
        -------
        None
            No return value.
        """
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
        """Fit a full-dimensional convex hull to labeled inside samples.

        Parameters
        ----------
        bounds : Box
            Lower and upper design bounds.
        samples : array_like
            Values with samples on the first axis.
        is_inside : array_like
            Boolean membership mask with exactly one entry per sample row.
        sampling_box_slack : float
            Fraction in [0, 1], default zero. Zero uses the tight inside-evidence
            box; one uses the relaxed evidence box. Projected outside evidence
            or data extrema set its faces. One need not reach outer bounds.
        normalize_variables : bool
            If true, fit the hull in unit-domain coordinates before transforming
            its facet equations back to physical design coordinates.
        normalize_growth_direction : bool
            If true, scale vertex-to-center directions by the design-domain
            widths before normalizing hull-growth directions.
        classification_tolerance : float | None
            Acceptance tolerance in stored facet-projection units; None uses
            local roundoff. Normalized fitting does not renormalize physical
            normals, so the tolerance need not represent a physical distance.
        trimming_options : PlanarTrimmingOptions | None
            Owned proposal settings; None selects the default read-only record.
        compute_variant_score : bool, default=False
            Score rows with ``variant_score_policy`` instead of the largest facet deficit.
        variant_score_policy : DeficitScoringPolicy | None, default=None
            Variant scoring policy; ``None`` selects ``DeficitScoringPolicy()``.
        fast_trial_membership : bool, default=False
            Let component trimming use the trial shortcuts of
            :meth:`shortcut_trial_membership`. False uses the full trial update.
        keep_only_defining_evidence : bool, default=False
            Keep only the hull vertices after each later full update (see the class
            attribute). The fit itself keeps every supplied row.

        Returns
        -------
        ConvexHullRegion
            Fitted hull and retained labeled evidence. Its ``volume`` is ``None`` when the
            physical volume underflows to zero or overflows; the membership is then available.

        Raises
        ------
        GeometryUnavailableError
            Status ``arithmetic-unavailable``: with ``normalize_variables=True``, a physical
            facet coefficient is outside the floating-point range.
            Status ``hull-consistency``: Qhull fails, or the facets disagree with the inside
            evidence by more than the rounding allowance of
            :class:`~designoptpy.core.geometry.ConvexPolytope`. The check applies in the fit
            coordinates and in the stored physical coordinates.

        Notes
        -----
        Normalized fitting transforms facet coefficients back to physical
        coordinates without making their normals unit length. A unit-domain facet
        ``n @ u + c <= 0`` with ``u = (x - lower) / width`` becomes
        ``(n / width) @ x + (c - (n / width) @ lower) <= 0``. A signed facet
        projection therefore scales with its stored normal. Only unit normals
        make that projection a signed physical distance.
        Normalized fitting multiplies the unit-domain hull volume by the domain measure with
        :func:`~designoptpy.core.geometry.box_measure`. That product has no intermediate
        overflow: on ``[0, 1e155]**2`` the plain side-length product ``1e310`` overflows, but
        the hull area ``0.5e-10 * 1e310 = 5e299`` is representable and is stored.
        The supported domain is ordinary engineering magnitudes in double precision.
        A coefficient that loses its nonzero direction raises the error above, because the
        facets then decide another membership. The fit never rescales the planes, so an
        explicit absolute facet tolerance keeps its meaning.

        The volume does not decide membership. A full-dimensional hull has a positive volume,
        so a physical volume of zero means underflow, and a volume that is not finite means
        overflow. For example, on ``[0, 1e-155]**2`` a triangle of unit area 5e-17 has the
        physical area 5e-327, below the smallest subnormal number. In physical coordinates on
        ``[0, 1e60]**6``, the simplex of the origin and the six axis points ``1e60`` has
        representable facets and the volume ``1e360 / 720``, above the float64 range; the
        Qhull volume is then ``+inf``. In both cases the fit keeps the
        facets and their membership, and it stores ``volume=None``: the measure is unavailable,
        not zero. Component trimming and SSO treat a region without a measure as unavailable
        geometry (status ``arithmetic-unavailable``) and keep the last accepted regions.

        Qhull computes the facets in floating-point arithmetic. For nearly degenerate
        evidence, its rounding error can exceed the allowance of the consistency check.
        A normalized fit adds the rounding of the unit coordinates and of the transformed
        coefficients. The same allowance decides default membership, so the fit does not
        relax it. It reports the hull as unavailable instead of as invalid evidence.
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
        """Return a slack-relaxed box around the active hull evidence.

        No call-time inputs.

        Zero slack uses the tight inside-evidence box. One uses the relaxed
        evidence box. Without definition evidence, the property interpolates the vertex box
        toward the outer bounds. Before fitting, it uses the pending box ``sampling_bounds``
        when set; otherwise it uses the outer domain.

        Returns
        -------
        Box
            Axis-aligned proposal limits around the retained hull evidence.

        Notes
        -----
        Each relaxed face reaches the nearest outside row whose other
        coordinates project inside the tight box. If no such row exists, data
        extrema set that face. Outer bounds clip both evidence boxes.
        The interpolation changes sampling proposals while hull equations still
        define membership.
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
        """Return the box outside which :meth:`classify` accepts no point.

        No call-time inputs.

        Returns
        -------
        Box
            The outer ``bounds`` of a fitted hull, or :attr:`sampling_box` before fitting.

        Notes
        -----
        A fitted hull accepts a point when every facet residual is at most the classification
        tolerance, and the point lies in ``bounds``. Near a sharp vertex, that tolerance accepts
        points far outside the vertex box. For the triangle (0, 0), (1, 0.01), (1, -0.01) with
        tolerance 1e-3, the hull accepts (-0.05, 0), which is 50 times the tolerance outside
        the vertex box. Only the hard outer bounds therefore contain every accepted point.
        Before fitting, classification is the inclusive test of the sampling box.
        """
        return self.sampling_box if self.equations is None else self.bounds

    @property
    def plot_envelope(self) -> Box:
        """Return the box that the candidate-space plotters cover with their grid.

        No call-time inputs.

        Before fitting, the property returns :attr:`sampling_box`: the pending box, or the outer
        ``bounds`` of an uninitialized region. A fitted hull returns the relaxed evidence box of
        :func:`_definition_boxes`, clipped to ``bounds``, or ``bounds`` without definition
        evidence.

        Returns
        -------
        Box
            Plotting box inside ``bounds`` that contains the region, up to the classification
            tolerance (see Notes).

        Notes
        -----
        The hull vertices are inside evidence, so the relaxed box contains the hull. It reaches
        to the nearest outside evidence, so a grid over it also shows the nearby excluded
        evidence.
        The classification tolerance can accept points slightly outside the vertex box (see
        :attr:`membership_box`); the plot does not show such points beyond the relaxed box.
        Before fitting, classification is the inclusive test of :attr:`sampling_box`, so that
        box contains the region exactly.
        """
        if self.equations is None:
            return self.sampling_box
        if self.definition is None:
            return self.bounds
        _, relaxed = _definition_boxes(self.definition, self.bounds)
        return relaxed

    @property
    def measure(self) -> float | None:
        """Return the hull volume, the pending box measure, or ``None`` when it is unavailable.

        No call-time inputs.

        Returns
        -------
        float | None
            Volume of a fitted hull, or ``None`` when its physical volume is outside the
            floating-point range (see :meth:`fit`). Before fitting, the exact measure of the
            pending box ``sampling_bounds``, zero for a flat box, or ``None`` for an
            uninitialized region without that box.

        Notes
        -----
        Before fitting, :meth:`classify` is the inclusive test of the pending box, so the box
        measure is the exact measure of the region.
        """
        if self.vertices is None and self.sampling_bounds is not None:
            return self.sampling_bounds.measure
        return self.volume

    @property
    def active_design(self) -> FloatArray:
        """Return retained inside definition points.

        No call-time inputs.

        Returns
        -------
        FloatArray
            Retained inside evidence with shape ``(n_active, dimension)``.
        """
        if self.definition is None:
            return np.empty((0, self.bounds.dimension), dtype=float)
        return self.definition.samples[self.definition.is_inside]

    def generated(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike | None = None,
    ) -> ConvexHullRegion:
        """Replace the convex-hull definition while preserving options.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.
        is_inside : array_like or None
            One Boolean membership label per sample row. If ``None``, label every supplied sample as
            inside.

        Returns
        -------
        ConvexHullRegion
            New hull fitted to samples labeled inside.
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
        """Return this region with only its hull vertices as evidence when the option is set.

        No call-time inputs.

        Returns
        -------
        ConvexHullRegion
            This region when ``keep_only_defining_evidence`` is false, or when the region has
            no evidence or no shape mask. Otherwise the same hull with the evidence rows of its
            vertices, the shape rows of :meth:`fit`, in their stored order.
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
        """Return this region with the corners of its pending box as prior inside evidence.

        No call-time inputs.

        A pending hull, unfitted with ``sampling_bounds`` and no definition, is its box. Its first
        fit merges new evidence with the ``2**dimension`` box corners, so labels that agree with
        the box never shrink it. A flat box has no full-dimensional hull, so it adds no corners;
        only the new evidence then defines the hull. Other regions are returned unchanged.

        Returns
        -------
        ConvexHullRegion
            This region, or a copy whose definition holds the box corners labeled inside.

        Raises
        ------
        GeometryUnavailableError
            Status ``work-limit``: the box has more than 100,000 corners (more than 16
            coordinates). The corner fit is then unavailable within the fixed limit.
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
        """Merge labeled evidence, letting new labels override repeated rows.

        When new evidence contains both inside and outside labels, its fitted
        geometry restricts prior inside evidence before refitting the merged
        definition. Object options remain attached to the new region.
        A pending full-width box contributes its corners as prior inside evidence.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.
        is_inside : array_like or None
            One Boolean membership label per sample row. If ``None``, label every supplied sample as
            inside.
        trimming_information : object | None
            Accepted but unused proposal descriptions. Labels determine the hull refit.

        Returns
        -------
        ConvexHullRegion
            Newly generated read-only hull fitted to the supplied samples.

        Raises
        ------
        GeometryUnavailableError
            Status ``work-limit``: the pending box has more than 100,000 corners. Other
            statuses: the fit is unavailable; :meth:`fit` states them.
        """

        del trimming_information
        points, labels = _merge_labeled_evidence(
            self._with_pending_box_evidence(), samples, is_inside
        )
        return self.generated(points, labels)._with_defining_evidence()

    def _fitted_membership(
        self, samples: FloatArray, is_inside: BoolArray, queries: FloatArray
    ) -> BoolArray:
        """Return which query rows lie in the hull fitted to labeled samples.

        The evidence merge uses this test to restrict prior inside evidence.

        Parameters
        ----------
        samples : FloatArray
            Validated finite rows with one column per domain coordinate.
        is_inside : BoolArray
            Aligned inside labels with at least one true entry.
        queries : FloatArray
            Validated finite rows to test.

        Returns
        -------
        BoolArray
            Membership of each query row in the fitted hull, as :meth:`classify` decides it.

        Raises
        ------
        GeometryUnavailableError, ValueError
            As for :meth:`generated` and :meth:`classify`.
        """
        return _inside_labels(self.generated(samples, is_inside), queries)

    def classify(self, samples: ArrayLike) -> RegionClassification:
        """Classify points by facet deficits and hard outer bounds.

        The hull score is the largest facet deficit: the facet residual minus its
        tolerance, the explicit classification tolerance or the inferred local
        roundoff. The returned score is the maximum of this score and the outer-box score.
        Membership requires both the hull test and the hard outer bounds.
        Before fitting, the classification is that of the sampling box.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.

        Returns
        -------
        RegionClassification
            Hull-and-box membership mask and one ranking score per row.
            Nonpositive scores identify accepted rows; positive scores identify
            violations. Scores need not be raw residuals or physical distances.

        Notes
        -----
        A facet inequality retains one side of a plane, a half-space. Their
        intersection defines the convex hull. Stored normal length sets the
        projection scale. A unit normal gives signed physical distance before
        the tolerance. Normalized fitting transforms normals without
        renormalizing them, and the final box maximum adds its own score scale.
        :meth:`~designoptpy.core.geometry.ConvexPolytope.classify` already
        includes the tolerance in each deficit, so an accepted row has a
        nonpositive hull score without a further adjustment.

        With ``compute_variant_score=True``, the facet deficits of
        :meth:`~designoptpy.core.geometry.ConvexPolytope.facet_deficits` go to
        ``variant_score_policy`` (see :class:`~designoptpy.core.evaluation.DeficitScoringPolicy`).
        The labels still require every facet deficit to be zero or negative, so membership is
        unchanged. The score then combines all facets, so it ranks rows by more than the closest
        facet.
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
        """Return the membership labels of :meth:`classify`, without the scores.

        Parameters
        ----------
        samples : array_like
            Finite values with samples on the first axis and one column per coordinate.

        Returns
        -------
        BoolArray, shape (n_samples,)
            True for a member row. The labels equal ``classify(samples).is_inside`` for every
            row, also with ``compute_variant_score``.

        Raises
        ------
        ValueError
            The samples are not a finite matrix with one column per coordinate, or a facet
            projection or its rounding allowance is not finite, as in :meth:`classify`.

        Notes
        -----
        A row is a member when it lies in the outer bounds and every facet deficit of
        :meth:`~designoptpy.core.geometry.ConvexPolytope.facet_deficits` is zero or negative.
        This is the label rule of :meth:`classify` for both scores. The method tests the facets
        only on the rows inside the bounds. Each facet projection sums its coordinate products
        in a fixed order, so the label of a row does not depend on the other rows of the call.
        The method computes no score: no facet maximum, no variant score, and no box violation
        score. The label path therefore raises only the errors of the label arithmetic. Errors
        that only the scores raise do not occur here: the score-range error of
        :meth:`~designoptpy.core.geometry.Box.classify` for a row far outside the bounds, and
        the errors of ``variant_score_policy``.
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
        """Initialize a separate pending region that is exactly a bounded local box.

        The region stores the box as ``sampling_bounds`` and no hull. Until evidence arrives,
        membership is the box, the measure is the box measure (zero for a flat box), and growth
        moves the box faces. The first update or trimming fits the hull to the new evidence
        merged with the box corners as prior inside evidence.

        Parameters
        ----------
        initial_box : Box
            Initial local box contained within the outer design domain. A zero-width interval,
            such as a point seed, is allowed.

        Returns
        -------
        ConvexHullRegion
            Pending region with the box, retaining all object options.

        Notes
        -----
        A convex hull needs points with full affine rank, so a flat box has no hull. The pending
        form represents every box, flat or not, with the same truthful membership and measure,
        and it defers the ``2**dimension`` corner enumeration to the first fit.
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
            Removal-mask columns and corresponding geometry description.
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
        """Refit the hull from labels after selected proposal removals.

        Parameters
        ----------
        samples : array_like
            Local component rows used to refresh definition evidence.
        is_inside : array_like
            Membership labels after the selected removals.
        information : sequence of object
            Accepted but unused proposal descriptions. The supplied labels determine the refit.
        trial : bool, default=False
            Accepted for the :class:`TrimmableCandidateRegion` contract. A hull fit has no
            cheaper trial form, so the hull and its membership do not depend on it. Only with
            ``keep_only_defining_evidence`` does a full update (``trial=False``) keep fewer
            evidence rows.

        Returns
        -------
        ConvexHullRegion
            Updated region with the same validated configuration.

        Raises
        ------
        RankDeficientEvidenceError
            The new inside rows of a mixed-label update, or the merged inside evidence, cannot
            span a full-dimensional hull (see Notes). The error is a
            ``TrimmingGeometryUnavailableError``.
        GeometryUnavailableError
            Status ``work-limit``: the pending box has more than 100,000 corners. Other
            statuses: the refit hull is unavailable; :meth:`fit` states them.

        Notes
        -----
        Plane masks select sample removals. Their equations do not become hull facets.
        The convex hull of merged inside evidence defines the returned region.
        A mixed-label update also restricts prior inside evidence through the new fitted hull.
        A pending full-width box supplies its corners as the prior inside evidence, so a
        refresh with labels that agree with the box keeps the box instead of shrinking it to
        the sample hull. Only outside labels can remove volume.

        **Rank test.** Each hull fit needs rows that span a full-dimensional hull: more than
        ``d`` rows whose differences have numerical rank ``d`` (see
        :func:`_spans_every_coordinate`). The update tests the new inside rows of a mixed-label
        update, which the restriction fit uses, and then the merged inside evidence. Rows that
        fail the test span a lower-dimensional set with zero measure. That set is well defined,
        but a hull region cannot represent it, so the update raises
        :class:`~designoptpy.sso.regions.base.RankDeficientEvidenceError` instead of a hull.
        Component trimming rejects a proposal trial with this error and counts it (see
        :func:`~designoptpy.sso.trim_components`). The test runs before Qhull, so a Qhull or
        consistency failure on rows that pass it stays an unavailable fit.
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
        """Return the exact membership of the trial region that the trial labels give.

        The trial region is ``apply_trimming(samples, is_inside, ..., trial=True)``. The method
        applies that full trial update and returns the membership of each trial row in it.

        Parameters
        ----------
        samples : array-like, shape (n_samples, dimension)
            Finite local trial rows in the domain coordinates.
        is_inside : array-like, shape (n_samples,)
            Binary trial labels. Later repeated rows override earlier rows.

        Returns
        -------
        BoolArray or None
            Membership of each trial row after trimming. ``None`` for a subclass, which can
            change the fit, when the trial evidence is rank-deficient, and when the trial
            geometry is unavailable. The caller then builds the trial region, which raises the
            error.

        Raises
        ------
        ValueError
            For invalid rows or labels, as :meth:`apply_trimming` raises.

        Notes
        -----
        A mixed-label update first fits the new inside rows to restrict the prior inside
        evidence. It then fits the merged inside rows. A full trial therefore costs two hull
        fits. This method runs both, so its membership and its availability are those of the
        full trial. A failed trial returns ``None``, so the caller builds the trial and sees
        its error. Component trimming rejects a rank-deficient trial
        (:class:`~designoptpy.sso.regions.base.RankDeficientEvidenceError`) and counts it. For
        another unavailable fit, it records the reason, and the search reports that it did not
        consider every proposal.

        Component trimming ranks the proposal on this membership without a trial region. The
        result depends only on this region, the rows, and the labels, so the trimming search
        can reuse it for a repeated trial. With ``fast_trial_membership=True``, component
        trimming first asks :meth:`shortcut_trial_membership`, which can skip the fits.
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
        """Return a trial membership from a shortcut that skips part of the full trial update.

        The method works only with ``fast_trial_membership=True``. It first tries the guarded
        shortcut, then the single-fit shortcut. It returns ``None`` when neither applies, and
        component trimming then uses the full trial of :meth:`trial_membership`. Component
        leanness asks the method for each trial of a leanness proposal as well, counts each
        answer in ``ComponentIterationRecord.leanness_shortcut_trials``, and builds the full
        update when the method gives no answer. A shortcut does not run the full update, so it
        cannot report that update as unavailable: a leanness search can then report complete
        where full trials would report it incomplete, and its safe set can hold a proposal
        whose full update is unavailable.

        Parameters
        ----------
        samples : array-like, shape (n_samples, dimension)
            Finite local trial rows in the domain coordinates.
        is_inside : array-like, shape (n_samples,)
            Binary trial labels. Later repeated rows override earlier rows.

        Returns
        -------
        BoolArray or None
            Membership of each trial row in the trial region that a shortcut gives. ``None``
            when ``fast_trial_membership`` is false, for a subclass, when no shortcut applies,
            when the trial evidence fails a rank test of the full trial, and when the single
            fit is unavailable.

        Raises
        ------
        ValueError
            For invalid rows or labels, as :meth:`apply_trimming` raises.

        Notes
        -----
        A full trial costs two hull fits: one fit of the kept rows restricts the prior inside
        evidence, and one fit of the merged rows gives the membership (see
        :meth:`trial_membership`). The two shortcuts skip part of that work.

        **Guarded shortcut.** It fits the rows labeled inside once and returns the labels when
        every other row lies beyond a support plane of that hull by more than a rounding band
        (see :func:`_removed_rows_leave_kept_hull`). It skips both trial fits. It applies only
        to the built-in class, an automatic or zero ``classification_tolerance``, no variant
        score, at most three coordinates, mixed labels, and rows in the domain. Its guard
        requires an inradius that makes both rank tests of the full trial pass (step 6 of that
        proof), so it never decides a rank-deficient trial.

        **Single-fit shortcut.** When every prior inside row occurs in the new rows, the new
        labels override all of them. The sorted unique inside coordinates of the final fit then
        depend only on the new rows. The shortcut fits those coordinates once and classifies
        the original rows. It skips the fit that restricts the prior evidence. It uses the same
        floating-point hull fit and tolerance as the final fit of a full trial, so its
        membership is exact in coordinates. A pending box contributes its corners as prior
        evidence and must pass the same test. Without prior evidence (an uninitialized region,
        or a pending flat box), a full trial has no restriction fit to skip, so the shortcut
        does not apply and the full trial runs. The shortcut also applies both rank tests of
        the full trial to the same rows: the new inside rows with their repeats, and the unique
        inside coordinates. The tolerance of the rank test grows with the row count, so repeated
        rows can fail the first test while the unique rows pass it. When a test fails, the
        shortcut does not apply, and the full trial rejects the rank-deficient trial. No
        shortcut therefore gives a membership to a trial that the full trial rejects.

        Speed: on the ``component_hull_4d`` benchmark (component SSO of two 2-D hulls), the
        option makes the Python run about 3.3 times as fast (ratio of the median run times),
        with the same regions.

        Limits:

        - The guarded shortcut assumes that a fit moves each facet outward by at most
          ``1024 * eps * E``, with ``E`` the domain diameter in the fit coordinates. Hull
          fitting gives no certified bound, so this is a numerical allowance, not a proof.
        - A shortcut skips fits that a full trial runs, so it does not record their failures.
          A skipped preliminary fit can fail in Qhull while the single fit works (its rank
          test is not skipped), and a
          skipped fit in three coordinates can fail the hull consistency check. For a proposal
          that is not selected, no failure is then recorded, so a search can report complete
          when the exact rule would report it incomplete. A selected proposal still receives
          the full update. Its failure is recorded, and component trimming raises
          ``ValueError`` when the full update gives another membership than the shortcut.
          Component trimming counts the trials that a shortcut decided in
          ``ComponentTrimResult.shortcut_trials``.

        The option is a reasonable choice for well-scaled hulls in few dimensions with many
        trimming passes, where the trial fits dominate the run time. Keep it off when a
        complete-search signal must be exact.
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
        """Return whether the guarded shortcut shows that the trial keeps the labels.

        Parameters
        ----------
        points : FloatArray, shape (n_samples, dimension)
            Validated finite trial rows.
        labels : BoolArray, shape (n_samples,)
            Validated trial labels.

        Returns
        -------
        bool
            True when :func:`_removed_rows_leave_kept_hull` shows that the trial membership
            equals ``labels``. False without a test for a variant score, a positive
            ``classification_tolerance``, more than three coordinates, labels that are not
            mixed, and a row outside the domain. Each of these cases can change the fit or
            raise an error in the fit.

        Notes
        -----
        The fit coordinates are the unit coordinates with ``normalize_variables``, and the
        physical coordinates otherwise. ``E`` bounds the distance between two domain points in
        those coordinates: ``2 * sqrt(d)`` in unit coordinates, and twice the norm of the
        largest absolute bound of each coordinate otherwise. The trial fits hold at most the
        trial rows, the definition rows, and the ``2**d`` corners of a pending box. A zero
        tolerance accepts fewer points than the automatic one, so the test holds for it too.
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
        """Return the trial membership with one hull fit when the evidence merge adds no rows.

        Parameters
        ----------
        points : FloatArray, shape (n_samples, dimension)
            Validated finite trial rows.
        labels : BoolArray, shape (n_samples,)
            Validated trial labels.

        Returns
        -------
        BoolArray or None
            Membership of each trial row in the trial region, or None without prior evidence,
            when the shortcut cannot prove that its single fit has exactly the final fit's
            inside coordinates, and when the rows fail a rank test of the full trial (see
            :meth:`shortcut_trial_membership`).

        Raises
        ------
        GeometryUnavailableError
            The single fit is unavailable. :meth:`fit` states the statuses.

        Notes
        -----
        The labels are mixed and prior evidence exists, so the full trial first tests the new
        inside rows, repeats included, and then the merged inside evidence (see
        :meth:`apply_trimming`). Every prior inside row occurs in the new rows, so the merged
        inside evidence is the unique new inside coordinates. The method tests both row sets.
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
        """Move hull vertices outward, clip to bounds, and refit the hull.

        A pending region has no hull. It grows its box faces instead, as a box region does, and
        stays pending without a fit. An uninitialized region, without ``sampling_bounds``, is the
        whole domain and is returned unchanged, so its measure stays unavailable.

        Parameters
        ----------
        growth_rate : float
            Nonnegative step in unit-domain coordinates along each normalized vertex direction,
            or the face growth of the pending box as a fraction of the domain widths.

        Returns
        -------
        ConvexHullRegion
            New read-only region expanded within its design bounds.

        Raises
        ------
        GeometryUnavailableError
            The refit hull is unavailable. :meth:`fit` states the statuses.
        ValueError
            ``growth_rate`` is negative or not finite.

        Notes
        -----
        Vertex positions and clipping use unit-domain coordinates. Direction
        normalization uses either unit-domain or physical displacement, according
        to normalize_growth_direction. Maximum-magnitude scaling prevents tiny
        nonzero directions and large physical directions from becoming zero.
        The vertex centroid supplies each direction. Each step stops at its first domain face.
        Refitting includes original and moved vertices, so the new hull contains the prior hull.
        A pending box grows by :func:`~designoptpy.core.geometry.grow_box`: each face moves outward
        by ``growth_rate`` times the domain width and is clipped to the domain. The corner fit
        waits for the first evidence, so growth enumerates no ``2**dimension`` corners.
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
        return ConvexHullRegion.fit(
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
        )
