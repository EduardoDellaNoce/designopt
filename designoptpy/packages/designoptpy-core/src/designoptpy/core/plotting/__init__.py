# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Create and format Matplotlib graphics used across DesignOptPy packages.

The functions apply changes to the supplied figure or axes. Local formatting preserves
application defaults. The caller controls when its figures are closed or removed.
"""

from designoptpy.core.plotting.colors import (
    SSO_COLORS,
    color_palette_ibm,
    color_palette_okabe_ito,
    color_palette_tol,
    color_palette_tum_lpl,
    colormap_cmocean,
    colormap_viridis,
    convert_base10hexcode_to_rgb,
    convert_color_name_or_hexcode_to_rgb,
    convert_hexcode_to_rgb,
    is_hex_color,
    sso_color,
)
from designoptpy.core.plotting.figures import (
    activate_graphics_object,
    format_figure_text,
    legend_valid,
    save_figure,
    save_gif_video_3d_azimuth_rotation,
    save_print_figure,
    set_figure_size,
    style_axes,
)
from designoptpy.core.plotting.geometry import (
    plot_circle_2d,
    plot_convex_hull_1d,
    plot_convex_hull_2d,
    plot_convex_hull_3d,
    plot_ellipse_2d,
    plot_ellipsoid_3d,
    plot_line_with_shaded_region,
    plot_sphere_3d,
)
from designoptpy.core.plotting.level_sets import crosses_level, marching_tetrahedra

__all__: list[str] = [
    "SSO_COLORS",
    "activate_graphics_object",
    "color_palette_ibm",
    "color_palette_okabe_ito",
    "color_palette_tol",
    "color_palette_tum_lpl",
    "colormap_cmocean",
    "colormap_viridis",
    "convert_base10hexcode_to_rgb",
    "convert_color_name_or_hexcode_to_rgb",
    "convert_hexcode_to_rgb",
    "crosses_level",
    "format_figure_text",
    "is_hex_color",
    "legend_valid",
    "marching_tetrahedra",
    "plot_circle_2d",
    "plot_convex_hull_1d",
    "plot_convex_hull_2d",
    "plot_convex_hull_3d",
    "plot_ellipse_2d",
    "plot_ellipsoid_3d",
    "plot_line_with_shaded_region",
    "plot_sphere_3d",
    "save_figure",
    "save_gif_video_3d_azimuth_rotation",
    "save_print_figure",
    "set_figure_size",
    "sso_color",
    "style_axes",
]
