"""Geometry and spatial-query primitives.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.geometry.box import Box, bounding_boxes, grow_box, points_in_box
from designopt.geometry.convex_hull import ConvexPolytope, convex_hull
from designopt.geometry.ellipsoid import (
    Ellipsoid,
    circle_2d,
    ellipse_2d,
    ellipsoid_3d,
    sphere_3d,
)
from designopt.geometry.spatial import (
    boundary_samples,
    closest_points_with_different_labels,
    grow_positive_label_region,
    region_limit_line_search,
    select_max_distance,
    sort_min_distance,
)

__all__: list[str] = [
    "Box",
    "ConvexPolytope",
    "Ellipsoid",
    "boundary_samples",
    "bounding_boxes",
    "circle_2d",
    "closest_points_with_different_labels",
    "convex_hull",
    "ellipse_2d",
    "ellipsoid_3d",
    "grow_box",
    "grow_positive_label_region",
    "points_in_box",
    "region_limit_line_search",
    "select_max_distance",
    "sort_min_distance",
    "sphere_3d",
]
