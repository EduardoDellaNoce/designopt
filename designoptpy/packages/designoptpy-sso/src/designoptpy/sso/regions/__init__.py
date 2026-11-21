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
