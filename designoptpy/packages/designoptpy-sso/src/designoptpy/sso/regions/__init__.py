# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Candidate regions of solution space optimization (SSO).

A candidate region is the set of designs that the search currently accepts for one component,
inside the design domain of that component. Component SSO keeps one region per component.
A :class:`ComponentLayout` maps the local coordinates of each component to the columns of the
full design. Every region provides the :class:`~designoptpy.sso.regions.base.CandidateRegion`
interface: classification, sampling box, measure, evidence, and growth. The built-in regions are:

- :class:`BoundingBoxRegion`: an axis-aligned box.
- :class:`ConvexHullRegion`: the convex hull of the inside evidence.
- :class:`PlanarRegion`: a box intersected with planar half-spaces.
- :class:`CornerRemovalRegion`: a box with open corners removed.
- :class:`AnalyticalRegion`: a caller-supplied score function, for tests and demonstrations
  only.

The package also holds the trimming proposal settings (:mod:`designoptpy.sso.regions.trimming`),
the geometry comparisons (:mod:`designoptpy.sso.regions.geometry`), and the samplers
(:mod:`designoptpy.sso.regions.sampling`). Every public name is importable from
``designoptpy.sso.regions``.

Point arrays have one sample per row, shape ``(n_samples, dimension)``, and indices are
zero-based. Classification gives each row a membership label and a score. The label is
authoritative; a nonpositive score marks an inside point. Built-in geometric regions include
their boundaries. Coordinates, distances, and measures are in design-variable units unless a
region normalizes them.

Supported numeric domain
------------------------
The region, trimming, and sampling formulas support ordinary engineering magnitudes in double
precision. They use their plain form and do not rescale differences, products, ratios, or
volumes that leave the float64 range. Outside this domain, a local check raises an error. It
never changes a membership label:

- Planar membership, reconstruction, and redundancy checks raise ``GeometryUnavailableError``
  with status ``arithmetic-unavailable`` when a projection or a unit-box coefficient is not
  finite. ``PlanarRegion.convex_hull_evidence`` and geometry comparisons report this status
  instead.
- ``PlanarCut`` raises ``ValueError`` when ``inward_normal / normalization`` is not finite or
  is zero in every entry.
- ``planar_trimming_candidates`` and ``corner_removal_candidates`` raise
  ``TrimmingGeometryUnavailableError`` when a span, distance, projection, anchor, or cut
  direction is not finite. Component trimming records such a proposal as unavailable, never as
  a proposal that removes no rows.
- A normalized ``ConvexHullRegion.fit`` raises ``GeometryUnavailableError``
  (``arithmetic-unavailable``) when a physical facet coefficient is not finite or underflows to
  zero. A fit whose physical volume underflows or overflows keeps its facets and membership,
  and its ``volume`` and ``measure`` are None: unavailable, not zero.
- Geometry changes and containment checks raise ``GeometryUnavailableError``
  (``arithmetic-unavailable``) when Qhull cannot build the hull of nearly flat vertices.
- ``sample_set_hit_and_run`` with the default chord locator raises ``ValueError`` when a
  proposal-box side length is not finite.

The finite checks cannot detect precision loss in finite results: ``(1e308 - 1) - 1e308``
rounds to zero instead of minus one. Keep coordinates, bounds, and cut anchors at comparable,
ordinary magnitudes. Growth, trimming, and walk directions divide each vector by its largest
magnitude before its Euclidean norm, so tiny and large finite directions do not become zero or
infinite.
"""

from .analytical import AnalyticalRegion
from .base import (
    MEASURE_ESTIMATION_SEED,
    CandidateRegion,
    GeometryComparable,
    MeasureEstimate,
    MeasureOptions,
    RegionClassification,
    RegionDefinition,
    RegionQuery,
    SamplingMethod,
    TrimmableCandidateRegion,
)
from .bounding_box import BoundingBoxRegion
from .convex_hull import ConvexHullRegion
from .corner import (
    CornerCut,
    CornerRemovalRegion,
    all_corner_directions,
    prune_corner_cuts,
)
from .geometry import (
    GeometryDescription,
    GeometryEvidence,
    GeometryUnavailableError,
    GeometryWorkPolicy,
    describe_geometry,
    geometry_change,
    geometry_change_evidence,
    geometry_is_subset,
    validate_geometry_comparable,
)
from .layout import ComponentLayout
from .planar import (
    PlanarCut,
    PlanarHullEvidence,
    PlanarRegion,
    prune_planar_cuts,
    prune_planar_cuts_by_witness,
)
from .sampling import (
    SamplingControls,
    SamplingLimitError,
    SamplingResult,
    sample_all_feasible,
    sample_individual_feasible,
    sample_set_hit_and_run,
)
from .trimming import CornerTrimmingOptions, PlanarTrimmingOptions

__all__ = [
    "MEASURE_ESTIMATION_SEED",
    "AnalyticalRegion",
    "BoundingBoxRegion",
    "CandidateRegion",
    "ComponentLayout",
    "ConvexHullRegion",
    "CornerCut",
    "CornerRemovalRegion",
    "CornerTrimmingOptions",
    "GeometryComparable",
    "GeometryDescription",
    "GeometryEvidence",
    "GeometryUnavailableError",
    "GeometryWorkPolicy",
    "MeasureEstimate",
    "MeasureOptions",
    "PlanarCut",
    "PlanarHullEvidence",
    "PlanarRegion",
    "PlanarTrimmingOptions",
    "RegionClassification",
    "RegionDefinition",
    "RegionQuery",
    "SamplingControls",
    "SamplingLimitError",
    "SamplingMethod",
    "SamplingResult",
    "TrimmableCandidateRegion",
    "all_corner_directions",
    "describe_geometry",
    "geometry_change",
    "geometry_change_evidence",
    "geometry_is_subset",
    "prune_corner_cuts",
    "prune_planar_cuts",
    "prune_planar_cuts_by_witness",
    "sample_all_feasible",
    "sample_individual_feasible",
    "sample_set_hit_and_run",
    "validate_geometry_comparable",
]
