"""Construct geometric regions and classify points against their boundaries.

Boxes use coordinate limits. A facet is a hull boundary face. Barycentric coordinates are
nonnegative point weights that sum to one and reconstruct a query point. Ellipsoids use
normalized principal-axis distances. Region operations load when requested to avoid circular
imports between geometry and region modules.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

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

if TYPE_CHECKING:
    from designopt.core.grid import DesignSpaceGridData, compute_design_space_grid_value
    from designopt.core.regions import (
        boundary_samples,
        closest_points_with_different_labels,
        grow_positive_label_region,
        region_limit_line_search,
        select_max_distance,
        sort_min_distance,
    )

_GRID_EXPORTS = frozenset({"DesignSpaceGridData", "compute_design_space_grid_value"})
_REGION_EXPORTS = frozenset(
    {
        "boundary_samples",
        "closest_points_with_different_labels",
        "grow_positive_label_region",
        "region_limit_line_search",
        "select_max_distance",
        "sort_min_distance",
    }
)


def __getattr__(name: str) -> object:
    """Load region exports only when a caller requests one."""

    if name in _GRID_EXPORTS:
        value = getattr(import_module("designopt.core.grid"), name)
    elif name in _REGION_EXPORTS:
        value = getattr(import_module("designopt.core.regions"), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List region functions in interactive module discovery without importing them yet.

    Lazy loading delays a module import until its function is first requested.
    """

    return sorted(set(globals()) | _REGION_EXPORTS | _GRID_EXPORTS)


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
