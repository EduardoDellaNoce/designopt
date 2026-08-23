"""Candidate-region geometry, lifecycle operations, and sampling algorithms.

Component SSO represents each component by an independent region embedded in
the full design domain.  This package provides bounding-box, convex-hull,
planar-cut, corner-removal, and combined region implementations plus uniform
and hit-and-run samplers, one submodule per region family behind the shared
:class:`~designopt.sso.regions.base.CandidateRegion` protocol.  Point arrays
are sample major with shape ``(n_samples, dimension)``.  Region tests include
their boundaries, use zero-based indices, and return a signed/ranked score
whose nonpositive values are inside.  Geometry and distances inherit
design-variable units unless a region explicitly normalizes coordinates.

Every public name stays importable from ``designopt.sso.regions``.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from .base import (
    MEASURE_ESTIMATION_SEED,
    CandidateRegion,
    RegionClassification,
    RegionDefinition,
    SamplingMethod,
)
from .bounding_box import BoundingBoxRegion
from .combined import (
    CombinedRegion,
    ComponentLayout,
)
from .convex_hull import ConvexHullRegion
from .corner import (
    CornerCut,
    CornerRemovalRegion,
    all_corner_directions,
    prune_corner_cuts,
)
from .planar import (
    PlanarCut,
    PlanarRegion,
    prune_planar_cuts,
)
from .sampling import (
    SamplingResult,
    sample_all_feasible,
    sample_individual_feasible,
    sample_set_hit_and_run,
)

__all__ = [
    "MEASURE_ESTIMATION_SEED",
    "BoundingBoxRegion",
    "CandidateRegion",
    "CombinedRegion",
    "ComponentLayout",
    "ConvexHullRegion",
    "CornerCut",
    "CornerRemovalRegion",
    "PlanarCut",
    "PlanarRegion",
    "RegionClassification",
    "RegionDefinition",
    "SamplingMethod",
    "SamplingResult",
    "all_corner_directions",
    "prune_corner_cuts",
    "prune_planar_cuts",
    "sample_all_feasible",
    "sample_individual_feasible",
    "sample_set_hit_and_run",
]
