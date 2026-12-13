# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Create and format Matplotlib graphics used across DesignOptPy packages.

The functions change only the figure or axes that the caller supplies. Local formatting keeps
the global Matplotlib defaults of the application. The caller decides when to close its figures.

Importing this package loads no submodule. Each public name loads its defining submodule on
first access, for example ``from designoptpy.core.plotting import color_palette_tol``. This is
a lazy import. A program that needs only color conversion or level-set extraction therefore
does not import the Matplotlib figure, axes, animation, and three-dimensional axes modules.
A missing plotting dependency raises its ImportError at the first access of a name that needs
it.

The submodules are :mod:`~designoptpy.core.plotting.colors` (palettes and colormaps),
:mod:`~designoptpy.core.plotting.style` (figure sizes and the shared color roles),
:mod:`~designoptpy.core.plotting.figures` (axes formatting, saving, and loading),
:mod:`~designoptpy.core.plotting.geometry` (shapes and shaded regions), and
:mod:`~designoptpy.core.plotting.level_sets` (isosurface extraction).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from designoptpy.core.plotting.colors import (
        SSO_COLORS,
        color_palette_ibm,
        color_palette_okabe_ito,
        color_palette_tol,
        colormap_cmocean,
        colormap_viridis,
        convert_base10hexcode_to_rgb,
        convert_color_name_or_hexcode_to_rgb,
        convert_hexcode_to_rgb,
        is_hex_color,
        sso_color,
    )
    from designoptpy.core.plotting.figures import (
        FIGURE_FILE_SUFFIX,
        ExactDecimalFormatter,
        format_figure_text,
        legend_valid,
        load_figure,
        request_redraw,
        save_figure,
        save_gif_video_3d_azimuth_rotation,
        save_print_figure,
        set_figure_size,
        style_axes,
        use_exact_decimal_ticks,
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
    from designoptpy.core.plotting.style import (
        BAD_COLOR,
        COLUMN_LAYOUTS,
        FONT_SIZE,
        GOLDEN_RATIO,
        GOOD_COLOR,
        GRID_WIDTH,
        INFEASIBLE_RING_COLOR,
        ISO_RATIO,
        ITEM_COLORS,
        ITEM_LINESTYLES,
        ITEMS_PER_LINE_STYLE,
        LEGEND_SPACING,
        LINE_WIDTH,
        MAGNITUDE_COLORMAP,
        MARKER_SIZE,
        MINIMUM_TEXT_SIZE,
        NEUTRAL_COLOR,
        NOTE_LINE_SPACING,
        PHASE_COLOR,
        PORTRAIT_HEIGHT_LIMIT,
        RASTER_DPI,
        RASTER_SHORT_SIDE,
        SHAPE_RATIOS,
        SIGNED_COLORMAP,
        SIGNED_ZERO_COLOR,
        SPINE_WIDTH,
        SQUARE_SIDE_LIMIT,
        TEXT_SIZE_FACTORS,
        TOL_BRIGHT,
        ColumnLayout,
        FigureColumn,
        FigureShape,
        TextCategory,
        column_layout,
        darker_color,
        figure_size,
        figure_style,
        is_light_color,
        item_color,
        nearest_shape_size,
        raster_dpi,
        text_color,
        text_size,
    )

__all__: list[str] = [
    "BAD_COLOR",
    "COLUMN_LAYOUTS",
    "FIGURE_FILE_SUFFIX",
    "FONT_SIZE",
    "GOLDEN_RATIO",
    "GOOD_COLOR",
    "GRID_WIDTH",
    "INFEASIBLE_RING_COLOR",
    "ISO_RATIO",
    "ITEMS_PER_LINE_STYLE",
    "ITEM_COLORS",
    "ITEM_LINESTYLES",
    "LEGEND_SPACING",
    "LINE_WIDTH",
    "MAGNITUDE_COLORMAP",
    "MARKER_SIZE",
    "MINIMUM_TEXT_SIZE",
    "NEUTRAL_COLOR",
    "NOTE_LINE_SPACING",
    "PHASE_COLOR",
    "PORTRAIT_HEIGHT_LIMIT",
    "RASTER_DPI",
    "RASTER_SHORT_SIDE",
    "SHAPE_RATIOS",
    "SIGNED_COLORMAP",
    "SIGNED_ZERO_COLOR",
    "SPINE_WIDTH",
    "SQUARE_SIDE_LIMIT",
    "SSO_COLORS",
    "TEXT_SIZE_FACTORS",
    "TOL_BRIGHT",
    "ColumnLayout",
    "ExactDecimalFormatter",
    "FigureColumn",
    "FigureShape",
    "TextCategory",
    "color_palette_ibm",
    "color_palette_okabe_ito",
    "color_palette_tol",
    "colormap_cmocean",
    "colormap_viridis",
    "column_layout",
    "convert_base10hexcode_to_rgb",
    "convert_color_name_or_hexcode_to_rgb",
    "convert_hexcode_to_rgb",
    "crosses_level",
    "darker_color",
    "figure_size",
    "figure_style",
    "format_figure_text",
    "is_hex_color",
    "is_light_color",
    "item_color",
    "legend_valid",
    "load_figure",
    "marching_tetrahedra",
    "nearest_shape_size",
    "plot_circle_2d",
    "plot_convex_hull_1d",
    "plot_convex_hull_2d",
    "plot_convex_hull_3d",
    "plot_ellipse_2d",
    "plot_ellipsoid_3d",
    "plot_line_with_shaded_region",
    "plot_sphere_3d",
    "raster_dpi",
    "request_redraw",
    "save_figure",
    "save_gif_video_3d_azimuth_rotation",
    "save_print_figure",
    "set_figure_size",
    "sso_color",
    "style_axes",
    "text_color",
    "text_size",
    "use_exact_decimal_ticks",
]

# Submodule that defines each public name.
_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "colors": (
        "SSO_COLORS",
        "color_palette_ibm",
        "color_palette_okabe_ito",
        "color_palette_tol",
        "colormap_cmocean",
        "colormap_viridis",
        "convert_base10hexcode_to_rgb",
        "convert_color_name_or_hexcode_to_rgb",
        "convert_hexcode_to_rgb",
        "is_hex_color",
        "sso_color",
    ),
    "figures": (
        "FIGURE_FILE_SUFFIX",
        "ExactDecimalFormatter",
        "format_figure_text",
        "legend_valid",
        "load_figure",
        "request_redraw",
        "save_figure",
        "save_gif_video_3d_azimuth_rotation",
        "save_print_figure",
        "set_figure_size",
        "style_axes",
        "use_exact_decimal_ticks",
    ),
    "geometry": (
        "plot_circle_2d",
        "plot_convex_hull_1d",
        "plot_convex_hull_2d",
        "plot_convex_hull_3d",
        "plot_ellipse_2d",
        "plot_ellipsoid_3d",
        "plot_line_with_shaded_region",
        "plot_sphere_3d",
    ),
    "level_sets": ("crosses_level", "marching_tetrahedra"),
    "style": (
        "BAD_COLOR",
        "COLUMN_LAYOUTS",
        "FONT_SIZE",
        "GOLDEN_RATIO",
        "GOOD_COLOR",
        "GRID_WIDTH",
        "INFEASIBLE_RING_COLOR",
        "ISO_RATIO",
        "ITEM_COLORS",
        "ITEM_LINESTYLES",
        "ITEMS_PER_LINE_STYLE",
        "LEGEND_SPACING",
        "LINE_WIDTH",
        "MAGNITUDE_COLORMAP",
        "MARKER_SIZE",
        "MINIMUM_TEXT_SIZE",
        "NEUTRAL_COLOR",
        "NOTE_LINE_SPACING",
        "PHASE_COLOR",
        "PORTRAIT_HEIGHT_LIMIT",
        "RASTER_DPI",
        "RASTER_SHORT_SIDE",
        "SHAPE_RATIOS",
        "SIGNED_COLORMAP",
        "SIGNED_ZERO_COLOR",
        "SPINE_WIDTH",
        "SQUARE_SIDE_LIMIT",
        "TEXT_SIZE_FACTORS",
        "TOL_BRIGHT",
        "ColumnLayout",
        "FigureColumn",
        "FigureShape",
        "TextCategory",
        "column_layout",
        "darker_color",
        "figure_size",
        "figure_style",
        "is_light_color",
        "item_color",
        "nearest_shape_size",
        "raster_dpi",
        "text_color",
        "text_size",
    ),
}
_EXPORT_SUBMODULE: dict[str, str] = {
    name: submodule for submodule, names in _SUBMODULE_EXPORTS.items() for name in names
}

# Type checkers read the static imports above, so they do not see this function. A module
# ``__getattr__`` would otherwise make every misspelled name a valid attribute for them.
if not TYPE_CHECKING:

    def __getattr__(name: str) -> object:
        """Load the submodule that defines a public name and return that name.

        Parameters
        ----------
        name : str
            Attribute name that the package namespace does not hold yet.

        Returns
        -------
        object
            The public function or constant. The package stores it, so later accesses do
            not call this function again.

        Raises
        ------
        AttributeError
            If ``name`` is not a public name of this package.
        """
        submodule = _EXPORT_SUBMODULE.get(name)
        if submodule is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        value = getattr(importlib.import_module(f"{__name__}.{submodule}"), name)
        globals()[name] = value
        return value


def __dir__() -> list[str]:
    """List the package attributes, including the public names not loaded yet.

    Returns
    -------
    list of str
        Sorted names of the loaded attributes and of every name in ``__all__``.
    """
    return sorted({*globals(), *__all__})
