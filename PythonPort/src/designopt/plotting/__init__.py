"""Matplotlib plotting primitives shared across DesignOpt domains.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.plotting.boxes import plot_box, plot_intervals
from designopt.plotting.classifiers import (
    DecisionClassifier,
    plot_classifier_decision_boundary_2d,
    plot_classifier_decision_boundary_3d,
    plot_classifier_training_data_2d,
    plot_classifier_training_data_3d,
)
from designopt.plotting.colors import (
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
from designopt.plotting.figures import (
    activate_graphics_object,
    format_figure_text,
    legend_valid,
    save_figure,
    save_gif_video_3d_azimuth_rotation,
    save_print_figure,
    set_figure_size,
    style_axes,
)
from designopt.plotting.geometry import (
    plot_circle_2d,
    plot_convex_hull_1d,
    plot_convex_hull_2d,
    plot_convex_hull_3d,
    plot_ellipse_2d,
    plot_ellipsoid_3d,
    plot_line_with_shaded_region,
    plot_sphere_3d,
)
from designopt.plotting.surrogates import plot_surrogate_boundary

__all__: list[str] = [
    "SSO_COLORS",
    "DecisionClassifier",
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
    "format_figure_text",
    "is_hex_color",
    "legend_valid",
    "plot_box",
    "plot_circle_2d",
    "plot_classifier_decision_boundary_2d",
    "plot_classifier_decision_boundary_3d",
    "plot_classifier_training_data_2d",
    "plot_classifier_training_data_3d",
    "plot_convex_hull_1d",
    "plot_convex_hull_2d",
    "plot_convex_hull_3d",
    "plot_ellipse_2d",
    "plot_ellipsoid_3d",
    "plot_intervals",
    "plot_line_with_shaded_region",
    "plot_sphere_3d",
    "plot_surrogate_boundary",
    "save_figure",
    "save_gif_video_3d_azimuth_rotation",
    "save_print_figure",
    "set_figure_size",
    "sso_color",
    "style_axes",
]
