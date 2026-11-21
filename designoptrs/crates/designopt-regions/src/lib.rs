//! Native region geometry with explicit evidence and bounded numerical work.
//!
//! A sample occupies one matrix row. Membership labels are authoritative.
//! Scores rank rows and need not equal physical distances. Finite evidence never certifies
//! that designs between samples are good. Geometry failures never become successful empty results.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod base;
mod box_region;
mod cuts;
mod dynamic;
mod geometry;
mod hull;
// Convex hulls of point matrices without a design domain.
mod point_hull;
mod sampling;
mod trimming;

pub use base::*;
pub use box_region::{BoundingBoxRegion, BoxRegionOptions};
pub use cuts::{
    CornerCut, CornerGrowthDirection, CornerRegionOptions, CornerRemovalRegion, PlanarCut,
    PlanarGrowthDirection, PlanarHullEvidence, PlanarHullOptions, PlanarHullStatus,
    PlanarRedundancyRule, PlanarRegion, PlanarRegionOptions, PlanarWitnessSource, ShapeDefinition,
    prune_corner_cuts, prune_corner_cuts_detailed, prune_planar_cuts, prune_planar_cuts_by_witness,
};
pub use dynamic::*;
pub use geometry::*;
pub use hull::{ConvexHullRegion, HullFacet, HullRegionOptions};
pub use point_hull::{
    ConvexHullFacets, FacePointPreference, FacetMembershipOptions, FacetReferences,
    InwardHullFacets, LinearProgrammingMembership, LinearProgrammingMembershipOptions,
    compute_convex_hull, find_convex_hull_facet_normal_inside, find_facet_reference_point_normal,
    is_in_convex_hull_linear_programming, is_in_convex_hull_with_facet_normal,
    is_in_convex_hull_with_facet_normal_with_callbacks,
};
pub use sampling::*;
pub use trimming::*;
