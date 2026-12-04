# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Candidate-region geometry, construction, update, growth, and sampling algorithms.

Component solution space optimization (SSO) represents each component by an independent region
embedded in the full design domain. This package provides bounding-box, convex-hull,
planar-cut, and corner-removal implementations, a test-only analytical region,
and uniform and hit-and-run samplers behind the shared
:class:`~designoptpy.sso.regions.base.CandidateRegion` required interface.  Point arrays
are arranged with one sample per row with shape ``(n_samples, dimension)``. Built-in geometric
regions include their boundaries and use zero-based indices. Classification returns authoritative
membership labels and a score whose nonpositive values indicate inside points. Analytical regions
use the caller's score and optional box intersection. Geometry and distances inherit
design-variable units unless a region explicitly normalizes coordinates.

Every public name stays importable from ``designoptpy.sso.regions``.

Supported numeric domain
------------------------
The region, trimming, and sampling formulas support ordinary engineering magnitudes in double
precision. They use their plain form and do not rescale differences, products, ratios, or
volumes that leave the float64 range. Outside this domain, a local check raises an error. It
never changes a membership label:

- Planar membership, reconstruction, and redundancy checks raise ``GeometryUnavailableError``
  with ``arithmetic-unavailable`` status when a projection or a unit-box coefficient is not
  finite. ``convex_hull_evidence`` and geometry comparisons report this status instead.
- ``PlanarCut`` raises ``ValueError`` when ``inward_normal / normalization`` is not finite or
  is zero in every entry.
- ``planar_trimming_candidates`` and ``corner_removal_candidates`` raise
  ``TrimmingGeometryUnavailableError`` when a span, distance, projection, anchor, or cut
  direction is not finite. Component trimming records such a proposal as unavailable, never as
  a proposal that removes no rows.
- A normalized ``ConvexHullRegion.fit`` raises ``GeometryUnavailableError``
  (``arithmetic-unavailable``) when a physical facet coefficient is not finite or underflows to
  zero. A fit whose physical volume underflows or overflows keeps its facets and membership,
  and its ``volume`` and ``measure`` are ``None``: unavailable, not zero.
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
