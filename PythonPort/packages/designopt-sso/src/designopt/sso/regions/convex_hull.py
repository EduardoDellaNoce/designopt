"""Represent candidate regions with convex hull vertices and facet equations.

The hull fits retained inside samples. Classification checks each facet and the outer design bounds.
Each facet equation defines a half-space. Their intersection contains the hull.
Optional unit-domain fitting improves scaling before equations return to physical coordinates.
Supported numeric domain: ordinary engineering magnitudes in double precision, with plain
formulas. The package README section "Supported numeric domain" lists the errors outside it.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import product

import numpy as np
from numpy.typing import ArrayLike

from designopt.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, as_float_array
from designopt.core.geometry import (
    Box,
    ConvexPolytope,
    HullConsistencyError,
    convex_hull,
    grow_box,
)

from ..geometry_policy import GeometryUnavailableError
from ._planar_geometry import unit_directions
from .base import (
    RegionClassification,
    RegionDefinition,
    TrimmingGeometryUnavailableError,
    _binary_labels,
    _definition_boxes,
    _merge_labeled_evidence,
    _points,
    _strict_logical,
    _validate_contained_box,
    _validate_region_fields,
)
from .planar import planar_trimming_candidates
from .trimming import PlanarTrimmingOptions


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
        True when ``n_rows > d`` and the scaled differences have numerical rank d, as
        :func:`numpy.linalg.matrix_rank` computes it with its default singular-value
        tolerance.
    """
    dimension = rows.shape[1]
    return rows.shape[0] > dimension and bool(
        np.linalg.matrix_rank((rows - rows[0]) / scale) == dimension
    )


@dataclass(frozen=True, slots=True, eq=False)
class ConvexHullRegion(ImmutableArrayRecord):
    """Convex candidate region represented by vertices and facet equations.

    Facet rows follow SciPy's ``normal @ point + offset <= 0`` convention.
    ``vertices/equations/volume=None`` together denote an uninitialized region.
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
        Convex-hull volume, or ``None`` when no full-dimensional hull exists.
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
        Explicit proposal envelope before a hull exists. ``None`` uses the outer domain.
    trimming_options : PlanarTrimmingOptions
        Read-only validated removal-proposal settings owned by this region.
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
    _classification_hull: ConvexPolytope | None = field(
        init=False,
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data."""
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
        if self.vertices is None or self.equations is None or self.volume is None:
            if not (self.vertices is None and self.equations is None and self.volume is None):
                raise ValueError("vertices, equations, and volume must be supplied together")
            ImmutableArrayRecord.__post_init__(self)
            return
        vertices = _points(self.vertices, self.bounds.dimension, "vertices")
        equations = as_float_array(self.equations, name="equations")
        if equations.ndim != 2 or equations.shape[1] != self.bounds.dimension + 1:
            raise ValueError("equations must have dimension + 1 columns")
        if not np.isfinite(equations).all() or not np.isfinite(self.volume) or self.volume < 0:
            raise ValueError("equations and volume must be finite and volume nonnegative")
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
        object.__setattr__(
            self,
            "_classification_hull",
            ConvexPolytope(
                vertices,
                reference_indices,
                equations,
                float(self.volume),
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

        Returns
        -------
        ConvexHullRegion
            Fitted hull and retained labeled evidence.

        Raises
        ------
        GeometryUnavailableError
            Status ``arithmetic-unavailable``: with ``normalize_variables=True``, a physical
            facet coefficient or the physical volume is outside the floating-point range.
            Status ``hull-consistency``: Qhull fails, or the facets disagree with the inside
            evidence by more than the rounding allowance of
            :class:`~designopt.core.geometry.ConvexPolytope`. The check applies in the fit
            coordinates and in the stored physical coordinates.

        Notes
        -----
        Normalized fitting transforms facet coefficients back to physical
        coordinates without making their normals unit length. A unit-domain facet
        ``n @ u + c <= 0`` with ``u = (x - lower) / width`` becomes
        ``(n / width) @ x + (c - (n / width) @ lower) <= 0``. A signed facet
        projection therefore scales with its stored normal. Only unit normals
        make that projection a signed physical distance.
        Normalized fitting multiplies the unit-domain hull volume by the domain measure.
        The supported domain is ordinary engineering magnitudes in double precision.
        A coefficient that loses its nonzero direction or a volume that is not finite
        or underflows to zero raises the error above. The fit never rescales the
        planes, so an explicit absolute facet tolerance keeps its meaning.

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
                    # Multiply the plain side lengths so the check below reports an overflowing
                    # volume as unavailable. Box.measure would raise ValueError instead.
                    volume = hull.measure * float(np.prod(bounds.lengths))
                # A facet coefficient that underflows to zero would change membership.
                if (
                    not np.all(np.isfinite(physical_equations))
                    or np.any((equations[:, :-1] != 0.0) & (normal == 0.0))
                    or not np.isfinite(volume)
                    or (hull.measure > 0.0 and volume == 0.0)
                ):
                    raise GeometryUnavailableError(
                        "physical hull facet arithmetic is outside the floating-point range",
                        status="arithmetic-unavailable",
                    )
                equations = physical_equations
            hull_vertices = np.unique(hull.facets)
            shape = np.zeros(points.shape[0], dtype=bool)
            shape[np.flatnonzero(labels)[hull_vertices]] = True
            return cls(
                bounds,
                selected[hull_vertices],
                equations,
                volume,
                RegionDefinition(points, labels, shape),
                sampling_box_slack,
                normalize_variables,
                normalize_growth_direction,
                classification_tolerance=classification_tolerance,
                trimming_options=PlanarTrimmingOptions()
                if trimming_options is None
                else trimming_options,
            )
        except HullConsistencyError as error:
            raise GeometryUnavailableError(
                "hull facets disagree with the inside evidence beyond the rounding allowance",
                status="hull-consistency",
            ) from error

    @property
    def sampling_box(self) -> Box:
        """Return a slack-relaxed box around the active hull evidence.

        Zero slack uses the tight inside-evidence box. One uses the relaxed
        evidence box. Without definition evidence, interpolate the vertex box
        toward outer bounds. Before fitting, use ``sampling_bounds`` when set;
        otherwise use the outer domain.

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
        if self.definition is not None:
            active, relaxed = _definition_boxes(self.definition, self.bounds)
        else:
            active = Box(np.min(self.vertices, axis=0), np.max(self.vertices, axis=0))
            relaxed = self.bounds
        slack = self.sampling_box_slack
        return Box(
            active.lower * (1 - slack) + relaxed.lower * slack,
            active.upper * (1 - slack) + relaxed.upper * slack,
        )

    @property
    def membership_box(self) -> Box:
        """Return the box outside which :meth:`classify` accepts no point.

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
    def measure(self) -> float | None:
        """Return hull volume, or ``None`` for an uninitialized region.

        Returns
        -------
        float | None
            Geometric measure. If unavailable, return ``None``.
        """
        return self.volume

    @property
    def active_design(self) -> FloatArray:
        """Return retained inside definition points.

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
        """

        del trimming_information
        points, labels = _merge_labeled_evidence(self, samples, is_inside)
        return self.generated(points, labels)

    def classify(self, samples: ArrayLike) -> RegionClassification:
        """Classify points by adjusted facet violations and hard outer bounds.

        Subtract an explicit classification tolerance from the largest facet
        residual. Clamp positive roundoff accepted by the hull test to zero.
        Return the maximum of this adjusted score and the outer-box score.
        Membership requires both the hull test and the hard outer bounds.
        Before fitting, use the sampling-box classification.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.

        Returns
        -------
        RegionClassification
            Hull-and-box membership mask and one adjusted ranking score per row.
            Nonpositive scores identify accepted rows; positive scores identify
            violations. Scores need not be raw residuals or physical distances.

        Notes
        -----
        A facet inequality retains one side of a plane, a half-space. Their
        intersection defines the convex hull. Stored normal length sets the
        projection scale. A unit normal gives signed physical distance before
        score adjustments. Normalized fitting transforms normals without
        renormalizing them, and the final box maximum adds its own score scale.
        """
        points = _points(samples, self.bounds.dimension)
        if self.equations is None:
            return RegionClassification(*self.sampling_box.classify(points))
        if self._classification_hull is None:
            raise RuntimeError("initialized hull is missing classification geometry")
        is_inside, score = self._classification_hull.classify(
            points, tolerance=self.classification_tolerance
        )
        if self.classification_tolerance is not None:
            score = score - self.classification_tolerance
        score = np.where(is_inside, np.minimum(score, 0.0), score)
        bounds_inside, bounds_score = self.bounds.classify(points)
        return RegionClassification(is_inside & bounds_inside, np.maximum(score, bounds_score))

    def initialize_from_box(self, initial_box: Box) -> ConvexHullRegion:
        """Initialize a separate region from a bounded local proposal box.

        Parameters
        ----------
        initial_box : Box
            Initial local envelope contained within the outer design domain.

        Returns
        -------
        ConvexHullRegion
            Region initialized from the envelope, retaining all object options.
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
            cheaper trial form, so the result does not depend on it.

        Returns
        -------
        ConvexHullRegion
            Updated region with the same validated configuration.

        Raises
        ------
        TrimmingGeometryUnavailableError
            Remaining inside evidence cannot span a full-dimensional hull.
        GeometryUnavailableError
            The refit hull is unavailable. :meth:`fit` states the statuses.

        Notes
        -----
        Plane masks select sample removals. Their equations do not become hull facets.
        The convex hull of merged inside evidence defines the returned region.
        A mixed-label update also restricts prior inside evidence through the new fitted hull.
        """
        points = _points(samples, self.bounds.dimension)
        labels = _binary_labels(is_inside, points.shape[0])
        fit_scale = (
            self.bounds.lengths if self.normalize_variables else np.ones(self.bounds.dimension)
        )
        # Mixed labels make the merge fit a hull to the new inside rows alone. Check those rows
        # first, so that a degenerate fit reports unavailable trimming geometry.
        needs_fresh_fit = self.definition is None or (np.any(labels) and np.any(~labels))
        if needs_fresh_fit and not _spans_every_coordinate(points[labels], fit_scale):
            raise TrimmingGeometryUnavailableError(
                "hull trimming needs full-dimensional inside evidence"
            )
        points, labels = _merge_labeled_evidence(self, points, labels)
        if not _spans_every_coordinate(points[labels], fit_scale):
            raise TrimmingGeometryUnavailableError(
                "hull trimming needs full-dimensional inside evidence"
            )
        return self.generated(points, labels)

    def expanded(self, growth_rate: float) -> ConvexHullRegion:
        """Move hull vertices outward, clip to bounds, and refit the hull.

        Parameters
        ----------
        growth_rate : float
            Nonnegative step in unit-domain coordinates along each normalized vertex direction.

        Returns
        -------
        ConvexHullRegion
            New read-only region expanded within its design bounds.

        Raises
        ------
        GeometryUnavailableError
            The refit hull is unavailable. :meth:`fit` states the statuses.
        ValueError
            An unfitted region grows from its proposal box, whose ``2**dimension`` corners would
            exceed the fixed limit of 100,000 points (more than 16 coordinates).

        Notes
        -----
        Vertex positions and clipping use unit-domain coordinates. Direction
        normalization uses either unit-domain or physical displacement, according
        to normalize_growth_direction. Maximum-magnitude scaling prevents tiny
        nonzero directions and large physical directions from becoming zero.
        The vertex centroid supplies each direction. Each step stops at its first domain face.
        Refitting includes original and moved vertices, so the new hull contains the prior hull.
        """
        if not np.isfinite(growth_rate) or growth_rate < 0:
            raise ValueError("growth_rate must be nonnegative and finite")
        if self.vertices is None:
            box = grow_box(self.sampling_box, self.bounds, growth_rate)
            if np.any(box.lengths == 0):
                return replace(self, sampling_bounds=box)
            if 2**box.dimension > 100_000:
                raise ValueError(
                    "hull growth from a box needs 2**dimension corner points, "
                    "which exceeds the fixed limit of 100,000"
                )
            points = np.asarray(list(product(*zip(box.lower, box.upper, strict=True))))
            return self.generated(points)
        coordinates = self.bounds.unit_coordinates(self.vertices)
        center_unit = np.mean(coordinates, axis=0)
        if self.normalize_growth_direction:
            unit = unit_directions(coordinates - center_unit)
        else:
            center = self.bounds.interpolate(center_unit[None, :])[0]
            unit = unit_directions(self.vertices - center)
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = np.where(
                unit > 0,
                (1.0 - coordinates) / unit,
                np.where(
                    unit < 0,
                    -coordinates / unit,
                    np.inf,
                ),
            )
        steps = np.minimum(growth_rate, np.min(distance, axis=1))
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
        )
