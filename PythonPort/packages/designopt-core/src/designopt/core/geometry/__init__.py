"""Geometry and spatial-query primitives.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.core.geometry.box import Box, bounding_boxes, grow_box, points_in_box
from designopt.core.geometry.convex_hull import (
    ConvexPolytope,
    compute_convex_hull,
    convex_hull,
    find_convex_hull_facet_normal_inside,
    find_facet_reference_point_normal,
    find_triangulation_facets,
    is_in_convex_hull_linear_programming,
    is_in_convex_hull_with_facet_normal,
)
from designopt.core.geometry.ellipsoid import (
    Ellipsoid,
    circle_2d,
    ellipse_2d,
    ellipsoid_3d,
    sphere_3d,
)
from designopt.core.regions import (
    DesignSpaceGridData,
    boundary_samples,
    closest_points_with_different_labels,
    compute_design_space_grid_value,
    grow_positive_label_region,
    region_limit_line_search,
    select_max_distance,
    sort_min_distance,
)

__all__: list[str] = [
    "Box",
    "ConvexPolytope",
    "DesignSpaceGridData",
    "Ellipsoid",
    "boundary_samples",
    "bounding_boxes",
    "circle_2d",
    "closest_points_with_different_labels",
    "compute_convex_hull",
    "compute_design_space_grid_value",
    "convex_hull",
    "ellipse_2d",
    "ellipsoid_3d",
    "find_convex_hull_facet_normal_inside",
    "find_facet_reference_point_normal",
    "find_triangulation_facets",
    "grow_box",
    "grow_positive_label_region",
    "is_in_convex_hull_linear_programming",
    "is_in_convex_hull_with_facet_normal",
    "points_in_box",
    "region_limit_line_search",
    "select_max_distance",
    "sort_min_distance",
    "sphere_3d",
]
