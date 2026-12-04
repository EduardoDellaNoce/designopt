# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Construct geometric regions and classify points against their boundaries.

:mod:`~designoptpy.core.geometry.box` holds axis-aligned boxes,
:mod:`~designoptpy.core.geometry.convex_hull` convex hulls with facet and linear-programming
membership tests, and :mod:`~designoptpy.core.geometry.ellipsoid` rotated ellipsoids.
Design-space grids are in :mod:`designoptpy.core.grid`. Labeled-sample region operations are
in :mod:`designoptpy.core.regions`.
"""

from __future__ import annotations

from designoptpy.core.geometry.box import (
    Box,
    bounding_boxes,
    box_measure,
    box_volumes,
    grow_box,
    points_in_box,
)
from designoptpy.core.geometry.convex_hull import (
    ConvexPolytope,
    FacePointPreference,
    HullConsistencyError,
    compute_affine_rank,
    compute_convex_hull,
    convex_hull,
    find_convex_hull_facet_normal_inside,
    find_facet_reference_point_normal,
    is_in_convex_hull_linear_programming,
    is_in_convex_hull_with_facet_normal,
)
from designoptpy.core.geometry.ellipsoid import (
    Ellipsoid,
    circle_2d,
    ellipse_2d,
    ellipsoid_3d,
    sphere_3d,
)

__all__: list[str] = [
    "Box",
    "ConvexPolytope",
    "Ellipsoid",
    "FacePointPreference",
    "HullConsistencyError",
    "bounding_boxes",
    "box_measure",
    "box_volumes",
    "circle_2d",
    "compute_affine_rank",
    "compute_convex_hull",
    "convex_hull",
    "ellipse_2d",
    "ellipsoid_3d",
    "find_convex_hull_facet_normal_inside",
    "find_facet_reference_point_normal",
    "grow_box",
    "is_in_convex_hull_linear_programming",
    "is_in_convex_hull_with_facet_normal",
    "points_in_box",
    "sphere_3d",
]
