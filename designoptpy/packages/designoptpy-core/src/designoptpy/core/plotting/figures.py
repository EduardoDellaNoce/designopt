# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Format individual figures and export graphics in portable formats.

The functions apply text, size, legend, and view controls to caller-supplied objects.
Temporary output files preserve completed destinations when rendering fails. Saved property
values restore views after animation or export.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from math import atan2, degrees, hypot
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np
from matplotlib import rcParams
from matplotlib.artist import Artist, ArtistInspector
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure, SubFigure
from matplotlib.legend import Legend
from matplotlib.text import Text
from mpl_toolkits.mplot3d.axes3d import Axes3D

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io.outputs import staged_output_files
from designoptpy.core.plotting.style import figure_style

if TYPE_CHECKING:
    from PIL import Image


def style_axes(axes: Axes, *, font_size: float = 12.0, grid: bool = True) -> Axes:
    """Give existing axes the sizes, grid, and frame of a DesignOptPy figure.

    Local changes preserve Matplotlib global defaults and other figures.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes to modify.
    font_size : float, default=12.0
        Positive base text size in points, as in
        :func:`designoptpy.core.plotting.style.figure_style`.
    grid : bool, default=True
        Whether to show the axes grid.

    Returns
    -------
    matplotlib.axes.Axes
        The same modified axes, so the caller can pass it to another operation.

    Raises
    ------
    ValueError
        If ``font_size`` is not positive and finite.

    Notes
    -----
    The sizes follow :func:`designoptpy.core.plotting.style.figure_style`: tick labels use
    ``font_size``, axis labels and the title use ``1.125 * font_size``, and legend text uses
    ``0.92 * font_size``. The grid is light (opacity 0.3, width 0.6 points) and lies behind the
    data. The top and right spines (frame lines) of two-dimensional axes are hidden. An existing
    legend loses its frame, as legends of :func:`designoptpy.core.plotting.style.figure_style`
    do. Three-dimensional axes also get the z-label size; their grid keeps Matplotlib's 3-D
    style, because ``Axes3D.grid`` only switches the grid on or off.

    The function keeps the font family. A figure created inside
    ``matplotlib.pyplot.rc_context(figure_style())`` also gets the Computer Modern font; the
    family must be set when the text is created.
    """
    if not np.isfinite(font_size) or font_size <= 0:
        raise ValueError("font_size must be finite and positive")
    style = figure_style(font_size=font_size)
    label_size = cast(float, style["axes.labelsize"])
    axes.tick_params(labelsize=font_size)
    axes.xaxis.label.set_fontsize(label_size)
    axes.yaxis.label.set_fontsize(label_size)
    axes.title.set_fontsize(cast(float, style["axes.titlesize"]))
    if isinstance(axes, Axes3D):
        axes.zaxis.label.set_fontsize(label_size)
        axes.grid(grid)
    else:
        if grid:
            axes.grid(True, alpha=style["grid.alpha"], linewidth=style["grid.linewidth"])
            axes.set_axisbelow(True)
        else:
            axes.grid(False)
        axes.spines[["top", "right"]].set_visible(False)
    legend = axes.get_legend()
    if legend is not None:
        legend.set_frame_on(False)
        for text in legend.get_texts():
            text.set_fontsize(cast(float, style["legend.fontsize"]))
    return axes


def activate_graphics_object(graphics_object: Artist | Axes | Figure) -> Artist | Axes | Figure:
    """Request a redraw of the figure that contains the supplied graphics object.

    Parameters
    ----------
    graphics_object : matplotlib Artist, Axes, or Figure
        Object whose figure canvas, the drawing surface, should redraw.

    Returns
    -------
    object
        The unchanged input object.

    Raises
    ------
    TypeError
        If graphics_object is not a Matplotlib artist, axes, or figure.

    Notes
    -----
    Matplotlib provides no portable application programming interface (API) for operating-system
    window focus. Request a canvas redraw, which also works without an interactive display.
    """

    if not isinstance(graphics_object, (Artist, Axes, Figure)):
        raise TypeError("graphics_object must be a Matplotlib artist, axes, or figure")
    owner: Figure | SubFigure | None
    if isinstance(graphics_object, Figure):
        owner = graphics_object
    elif isinstance(graphics_object, Axes):
        owner = graphics_object.figure
    else:
        owner = graphics_object.figure
    if owner is not None:
        owner.canvas.draw_idle()
    return graphics_object


def format_figure_text(
    figure: Figure,
    *,
    interpreter: str = "latex",
    text_font_size: float = 12.0,
    axes_font_size: float = 12.0,
    label_font_size: float = 13.5,
    title_font_size: float = 13.5,
    legend_font_size: float = 11.04,
    use_minimum_font_size: bool = True,
) -> Figure:
    """Apply text sizes and math parsing to text objects within one figure.

    The changes affect that figure alone and can preserve larger existing text sizes.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure whose existing text objects are modified.
    interpreter : {"latex", "tex", "none"}, default="latex"
        Enable or disable Matplotlib math parsing for text.
    text_font_size : float, default=12.0
        Positive size in points applied to general text objects.
    axes_font_size : float, default=12.0
        Positive tick-label size in points.
    label_font_size : float, default=13.5
        Positive axis-label size in points.
    title_font_size : float, default=13.5
        Positive axes-title size in points.
    legend_font_size : float, default=11.04
        Positive legend-text size in points.
    use_minimum_font_size : bool, default=True
        Preserve an existing larger size instead of replacing it.

    Returns
    -------
    matplotlib.figure.Figure
        The same modified figure.

    Raises
    ------
    ValueError
        If a font size is not positive and finite, or interpreter is unsupported.

    Notes
    -----
    Each text object gets one size: tick labels, axis labels, titles, and legend texts get their
    category size, and every other text object gets ``text_font_size``. The title category
    holds the centered axes title (``axes.set_title(...)`` with the default ``loc="center"``).
    Left and right axes titles, legend titles, and figure or subfigure titles
    (``suptitle``) are other text objects, so they get ``text_font_size``.
    With use_minimum_font_size=True, take the larger of the stored and requested sizes.
    The latex and tex settings enable Matplotlib's math parsing; none disables it.

    The default sizes are those of :func:`designoptpy.core.plotting.style.figure_style` with its
    default base size of 12 points: axis labels and titles are 1.125 times and legends 0.92
    times the base size. The function keeps the font family of each text object.
    """

    sizes = np.asarray(
        [text_font_size, axes_font_size, label_font_size, title_font_size, legend_font_size]
    )
    if np.any(~np.isfinite(sizes)) or np.any(sizes <= 0):
        raise ValueError("font sizes must be finite and positive")
    normalized_interpreter = interpreter.casefold()
    if normalized_interpreter not in {"latex", "tex", "none"}:
        raise ValueError("interpreter must be 'latex', 'tex', or 'none'")

    def apply(text: Text, size: float) -> None:
        """Apply the selected text-category size and math-parsing preference.

        Parameters
        ----------
        text : matplotlib.text.Text
            Existing text object to modify in place.
        size : float
            Category font size. When ``use_minimum_font_size`` is true, an existing larger
            size is retained.

        Returns
        -------
        None
            The method modifies ``text`` in place. It reads the selected interpreter and
            minimum-size policy from the enclosing formatting call.
        """
        text.set_fontsize(max(float(text.get_fontsize()), size) if use_minimum_font_size else size)
        text.set_parse_math(normalized_interpreter != "none")

    # Each text gets exactly one category size. Applying the general size first would let a
    # larger general size win under the minimum-size policy, for example in legends.
    categorized: list[tuple[Text, float]] = []
    for axes in figure.axes:
        if not use_minimum_font_size:
            axes.tick_params(labelsize=axes_font_size)
        for axis in (axes.xaxis, axes.yaxis, *([axes.zaxis] if hasattr(axes, "zaxis") else [])):
            categorized.extend(
                (label, axes_font_size) for label in axis.get_ticklabels(which="both")
            )
            categorized.append((axis.label, label_font_size))
        categorized.append((axes.title, title_font_size))
    # Axes legends and figure-level legends (``figure.legend``) are both legend texts.
    for legend in figure.findobj(match=Legend):
        categorized.extend((text, legend_font_size) for text in legend.get_texts())
    category_ids = {id(text) for text, _ in categorized}
    for text in figure.findobj(match=Text):
        if id(text) not in category_ids:
            apply(text, text_font_size)
    for text, size in categorized:
        apply(text, size)
    return figure


def legend_valid(
    axes: Axes,
    handles: Sequence[Artist | None],
    labels: Sequence[str],
    **legend_options: object,
) -> Legend | None:
    """Create a legend from attached graphics objects (Matplotlib artists) with nonempty labels.

    The function discards absent or removed graphics objects, so the legend represents
    visible entries.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes.
    handles, labels : sequence
        Equal-length artist and text sequences.
    **legend_options : object
        Options forwarded to Matplotlib.

    Returns
    -------
    matplotlib.legend.Legend or None
        Created legend, or ``None`` if no valid pair remains.

    Raises
    ------
    ValueError
        If handles and labels have different lengths.

    Notes
    -----
    The function omits detached artists, ``None`` artists, and empty labels. A detached artist
    no longer belongs to a figure. It passes ``legend_options`` to
    :meth:`matplotlib.axes.Axes.legend`.
    """

    if len(handles) != len(labels):
        raise ValueError("handles and labels must have equal lengths")
    pairs = [
        (handle, label)
        for handle, label in zip(handles, labels, strict=True)
        if handle is not None and handle.figure is not None and label
    ]
    if not pairs:
        return None
    options = cast(dict[str, Any], legend_options)
    return axes.legend([pair[0] for pair in pairs], [pair[1] for pair in pairs], **options)


# Physical length units of a figure size or a window position: each accepted spelling (in
# lowercase) maps to the number of units in one inch. 1 in = 2.54 cm = 25.4 mm = 72 pt.
# Pixels have no fixed physical length. Their count per inch is the figure resolution
# (``figure.dpi``), so they are handled separately.
_LENGTH_UNITS_PER_INCH: Final[Mapping[str, float]] = MappingProxyType(
    {
        **dict.fromkeys(("inch", "inches", "in"), 1.0),
        **dict.fromkeys(("centimeter", "centimeters", "centimetre", "centimetres", "cm"), 2.54),
        **dict.fromkeys(("millimeter", "millimeters", "millimetre", "millimetres", "mm"), 25.4),
        **dict.fromkeys(("point", "points", "pt"), 72.0),
    }
)
_PIXEL_UNIT_NAMES: Final[frozenset[str]] = frozenset({"pixel", "pixels", "px"})
# Units that are relative to the screen or to the system font, with the reason for rejection.
_SCREEN_RELATIVE_UNITS: Final[Mapping[str, str]] = MappingProxyType(
    {"normalized": "the screen", "characters": "the system font"}
)
_SUPPORTED_LENGTH_UNITS_TEXT: Final = "use inches, centimeters, millimeters, points, or pixels"


def _units_per_inch(figure: Figure, units: str) -> float:
    """Return how many of the requested length units make one inch on this figure.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure whose resolution (``figure.dpi``, pixels per inch) defines a pixel.
    units : str
        One accepted spelling of inches, centimeters, millimeters, points, or pixels, in any
        letter case.

    Returns
    -------
    float
        Positive units per inch: 1 for inches, 2.54 for centimeters, 25.4 for millimeters,
        72 for points, and ``figure.dpi`` for pixels.

    Raises
    ------
    ValueError
        If ``units`` is screen-relative (``"normalized"``, ``"characters"``) or unknown. Every
        message contains the word "units".
    """
    unit = units.casefold()
    if unit in _PIXEL_UNIT_NAMES:
        return float(figure.dpi)
    if unit in _LENGTH_UNITS_PER_INCH:
        return _LENGTH_UNITS_PER_INCH[unit]
    if unit in _SCREEN_RELATIVE_UNITS:
        raise ValueError(
            f"figure-size units {unit!r} are relative to {_SCREEN_RELATIVE_UNITS[unit]} "
            f"and are not supported; {_SUPPORTED_LENGTH_UNITS_TEXT}"
        )
    raise ValueError(f"unsupported figure-size units {units!r}; {_SUPPORTED_LENGTH_UNITS_TEXT}")


def set_figure_size(
    figure: Figure,
    size: Sequence[float] | None = None,
    *,
    units: str = "inches",
    position: Sequence[float] | None = None,
) -> Figure:
    """Set a figure's physical size and, when supported, its window position.

    ``size=None`` keeps the current size, and ``position=None`` keeps the window where it is.
    With both ``None``, the function changes nothing and returns the figure. The function
    checks ``units``, ``size``, and ``position`` before it changes anything, so an invalid
    call leaves the figure unchanged.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to resize.
    size : sequence of float, optional
        Two positive finite values: width and height in ``units``. ``None`` keeps the
        current size.
    units : str, default="inches"
        Length unit of ``size`` and ``position``, in any letter case:

        - inches: ``"inch"``, ``"inches"``, ``"in"``;
        - centimeters: ``"centimeter(s)"``, ``"centimetre(s)"``, ``"cm"`` (2.54 per inch);
        - millimeters: ``"millimeter(s)"``, ``"millimetre(s)"``, ``"mm"`` (25.4 per inch);
        - points: ``"point"``, ``"points"``, ``"pt"`` (72 per inch);
        - pixels: ``"pixel"``, ``"pixels"``, ``"px"`` (``figure.dpi`` per inch).

        The function checks the units also when ``size`` and ``position`` are ``None``.
    position : sequence of float, optional
        Two finite coordinates in ``units``: the top-left corner of the figure window,
        measured from the top-left corner of the screen. The window belongs to the graphical
        user interface (GUI) of the Matplotlib display backend. ``None`` keeps the window
        where it is.

    Returns
    -------
    matplotlib.figure.Figure
        The same figure, so the caller can pass it to another operation.

    Raises
    ------
    ValueError
        If ``units`` is unsupported or screen-relative (the message names the unit and the
        reason), if ``size`` does not hold two positive finite values, or if ``position`` does
        not hold two finite values.

    Notes
    -----
    Physical units convert to inches with 1 in = 2.54 cm = 25.4 mm = 72 pt. A pixel is a
    device pixel of the figure: ``inches = pixels / figure.dpi``. A point (1/72 inch) is the
    unit of Matplotlib text sizes, so a size in points relates the figure to its text.

    The position is applied only when the display backend has a movable window (the Qt
    ``move`` method or the Tk ``wm_geometry`` method). A noninteractive canvas, such as the
    canvas of a saved figure, keeps the size change and ignores the position.

    Screen-relative units (``"normalized"``, a fraction of the screen, and ``"characters"``,
    a multiple of the system font size) are not supported. A saved figure has no screen, and
    Matplotlib exposes no portable screen or system-font metrics.
    """

    units_per_inch = _units_per_inch(figure, units)
    inches: FloatArray | None = None
    if size is not None:
        values = np.asarray(size, dtype=float).reshape(-1)
        if values.size != 2 or np.any(~np.isfinite(values)) or np.any(values <= 0):
            raise ValueError("size must contain two positive finite values")
        inches = values / units_per_inch
    pixels: FloatArray | None = None
    if position is not None:
        location = np.asarray(position, dtype=float).reshape(-1)
        if location.size != 2 or np.any(~np.isfinite(location)):
            raise ValueError("position must contain two finite values")
        pixels = location * (float(figure.dpi) / units_per_inch)
    if inches is not None:
        figure.set_size_inches(float(inches[0]), float(inches[1]), forward=True)
    if pixels is not None:
        _move_figure_window(figure, pixels)
    return figure


def _move_figure_window(figure: Figure, pixels: FloatArray) -> None:
    """Move the graphical user interface (GUI) window when the display backend supports it.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure whose canvas manager may expose a GUI window.
    pixels : numpy.ndarray
        Two finite screen coordinates in pixels: the top-left window corner, measured from
        the top-left screen corner. Each coordinate is rounded to a whole pixel.

    Returns
    -------
    None
        Move a supported GUI window in place. A noninteractive canvas remains unchanged.

    Notes
    -----
    The Qt ``move`` method and the Tk ``wm_geometry`` method both place the top-left window
    corner. Noninteractive canvases have no movable window and remain unchanged.
    """

    window = getattr(figure.canvas.manager, "window", None)
    if window is not None:
        if hasattr(window, "move"):
            window.move(round(float(pixels[0])), round(float(pixels[1])))
        elif hasattr(window, "wm_geometry"):
            window.wm_geometry(f"+{round(float(pixels[0]))}+{round(float(pixels[1]))}")


def save_figure(
    figure: Figure,
    path: str | Path,
    *,
    formats: Iterable[str] = ("png",),
    dpi: int = 150,
    transparent: bool = False,
    savefig_options: Mapping[str, object] | None = None,
) -> tuple[Path, ...]:
    """Save a caller-supplied figure in one or more portable formats.

    The function renders every format to temporary files before replacing any destination.
    A handled rendering failure preserves prior destinations.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to export.
    path : path_like
        Base filename; its existing suffix is replaced for each format.
    formats : iterable of str, default=("png",)
        Any of Portable Network Graphics (PNG), Portable Document Format (PDF), Scalable
        Vector Graphics (SVG), Encapsulated PostScript (EPS), Joint Photographic Experts
        Group (JPEG), or Tagged Image File Format (TIFF) spellings.
    dpi : int, default=150
        Pixel-image resolution passed to Matplotlib.
    transparent : bool, default=False
        Whether to save transparent backgrounds.
    savefig_options : mapping, optional
        Extra keyword arguments for :meth:`Figure.savefig`, overriding the format, dots per
        inch (DPI), transparency, and tight bounding-box defaults.

    Returns
    -------
    tuple of pathlib.Path
        Created paths in requested order.

    Raises
    ------
    ValueError
        If a format is unsupported or a destination is invalid.
    OSError
        If filesystem staging or replacement fails.
    BaseExceptionGroup
        If recovery or temporary-file cleanup also fails.

    Notes
    -----
    All formats render before any destination is replaced. A handled rendering or commit failure
    preserves prior destination bytes and removes newly created outputs. Recovery failures
    retain backups as documented by :func:`designoptpy.core.io.outputs.staged_output_files`. The
    figure remains under the caller's control and is neither closed nor reformatted.
    """
    destination = Path(path)
    supported = {"png", "pdf", "svg", "eps", "jpg", "jpeg", "tif", "tiff"}
    format_values = (formats,) if isinstance(formats, str) else tuple(formats)
    normalized = tuple(item.lower().lstrip(".") for item in format_values)
    invalid = set(normalized) - supported
    if invalid:
        raise ValueError(f"unsupported figure formats: {sorted(invalid)}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    created = tuple(destination.with_suffix(f".{name}") for name in normalized)
    render_formats = tuple(dict.fromkeys(normalized))
    options = dict(savefig_options or {})
    with staged_output_files(tuple(dict.fromkeys(created))) as staged:
        for format_name, temporary in zip(render_formats, staged, strict=True):
            merged = {
                "format": format_name,
                "dpi": dpi,
                "transparent": transparent,
                "bbox_inches": "tight",
            }
            merged.update(options)
            figure.savefig(temporary, **cast(dict[str, Any], merged))
    return created


def save_print_figure(
    figure: Figure,
    filename: str | Path,
    *,
    units: str = "centimeters",
    size: Sequence[float] | None = None,
    position: Sequence[float] | None = None,
    color: object = "white",
    paper_type: str = "A4",
    paper_orientation: str = "current",
    print_format: Iterable[str] = ("png",),
    resolution: int | None = None,
    eps_bounding_box: str = "tight",
    figure_options: Mapping[str, object] | None = None,
) -> tuple[Path, ...]:
    """Save a figure in one or more formats with physical size, paper, and color controls.

    The function validates controls before changing the figure. Successful exports retain the
    selected figure settings. A failed export restores the figure settings; the Notes give the
    details.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure modified and exported.
    filename : path_like
        Base destination filename; each requested format replaces its suffix.
    units : str, default="centimeters"
        Length unit of ``size`` and ``position``: inches, centimeters, millimeters, points
        (72 per inch), or pixels (``figure.dpi`` per inch), with the spellings of
        :func:`set_figure_size`. It is used only when ``size`` or ``position`` is given.
    size : sequence of float, optional
        Two positive figure dimensions in ``units``. ``None`` keeps the current size.
    position : sequence of float, optional
        Two coordinates in ``units`` of the top-left corner of the graphical user interface
        (GUI) window, measured from the top-left screen corner. ``None`` keeps the window
        where it is.
    color : color-like, default="white"
        Figure background color applied before export.
    paper_type : str, default="A4"
        Nonempty paper name used for oriented Encapsulated PostScript (EPS) output.
    paper_orientation : {"current", "portrait", "landscape"}, default="current"
        Orientation used for EPS output when not ``"current"``.
    print_format : iterable of str, default=("png",)
        Requested formats: ``"jpg"`` (or ``"jpeg"``), ``"png"``, ``"tif"`` (or ``"tiff"``),
        ``"tif-compressed"``, ``"pdf"``, ``"eps"``, and ``"svg"``. Case and leading dots are
        ignored.
    resolution : int, optional
        Pixel-image dots per inch (DPI); ``None`` or zero uses the current figure DPI.
    eps_bounding_box : {"tight", "loose"}, default="tight"
        Bounding-box mode used for EPS output. ``"loose"`` requires EPS output.
    figure_options : mapping, optional
        Properties applied through :meth:`Figure.set` before saving.

    Returns
    -------
    tuple of pathlib.Path
        Created output paths in de-duplicated format order.

    Raises
    ------
    ValueError
        If an option, a format, or a destination is invalid.
    OSError
        If filesystem staging or replacement fails.
    BaseExceptionGroup
        If recovery or temporary-file cleanup also fails.

    Notes
    -----
    The controls are the ones that the Matplotlib export interface implements: format, DPI,
    bounding box, and EPS paper type and orientation. Matplotlib has no control for the
    renderer, the EPS language level, an EPS preview, the EPS color space, or black-and-white
    EPS output, so this function offers none. For grayscale EPS output, give the artists gray
    colors and request ``"eps"``. Enhanced Metafile (EMF) output is not available.

    All formats render to temporary files before committing completed outputs. Handled
    rendering or commit failures preserve prior destination bytes and remove newly created
    outputs. Recovery failures retain backups as described by
    :func:`designoptpy.core.io.outputs.staged_output_files`. Before changing the figure, the
    exporter stores every readable, settable figure property. A failed export restores changed
    properties only. Resolution is restored before physical size because both affect pixel
    dimensions. Layout aliases share the saved layout engine and its settings. The exporter
    does not store the window position of the graphical user interface (GUI), so a supported
    window movement can remain after an export failure.
    """

    normalized_orientation = paper_orientation.casefold()
    if normalized_orientation not in {"current", "portrait", "landscape"}:
        raise ValueError("paper_orientation must be 'current', 'portrait', or 'landscape'")
    if not isinstance(paper_type, str) or not paper_type:
        raise ValueError("paper_type must be nonempty text")
    if resolution is not None and (
        isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 0
    ):
        raise ValueError("resolution must be a nonnegative integer or None")
    normalized_bbox = eps_bounding_box.casefold()
    if normalized_bbox not in {"tight", "loose"}:
        raise ValueError("eps_bounding_box must be 'tight' or 'loose'")

    format_aliases = {
        "jpeg": "jpg",
        "tiff": "tif",
        "tiff-compressed": "tif-compressed",
    }
    print_values = (print_format,) if isinstance(print_format, str) else tuple(print_format)
    normalized_formats = tuple(str(item).casefold().lstrip(".") for item in print_values)
    requested = tuple(format_aliases.get(item, item) for item in normalized_formats)
    supported = {"jpg", "png", "tif", "tif-compressed", "pdf", "eps", "svg"}
    invalid = set(requested) - supported
    if invalid:
        raise ValueError(f"unsupported figure formats: {sorted(invalid)}")
    requested = tuple(dict.fromkeys(requested))
    if normalized_bbox != "tight" and "eps" not in requested:
        raise ValueError("EPS-specific options require EPS output")
    if not requested:
        raise ValueError("at least one print format is required")
    if not np.all(np.isfinite(to_rgba(cast(Any, color)))):
        raise ValueError("color must contain finite channels")

    destination = Path(filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    dpi = round(figure.dpi) if resolution in {None, 0} else resolution
    # These aliases change size or layout. Their canonical properties are saved instead.
    property_aliases = {
        "figwidth",
        "figheight",
        "constrained_layout",
        "constrained_layout_pads",
        "tight_layout",
    }
    original_properties: dict[str, object] = {}
    for name in ArtistInspector(figure).get_setters():
        getter = getattr(figure, f"get_{name}", None)
        if name not in property_aliases and getter is not None:
            value = getter()
            original_properties[name] = value.copy() if isinstance(value, np.ndarray) else value
    original_layout_engine = figure.get_layout_engine()
    original_layout_settings = (
        None if original_layout_engine is None else original_layout_engine.get().copy()
    )
    render_plans: list[tuple[Path, dict[str, object]]] = []
    for requested_format in requested:
        output_format = (
            "tiff" if requested_format in {"tif", "tif-compressed"} else requested_format
        )
        suffix = ".tif" if requested_format in {"tif", "tif-compressed"} else f".{output_format}"
        output = (
            destination.with_name(destination.stem + "-compressed").with_suffix(suffix)
            if requested_format == "tif-compressed"
            else destination.with_suffix(suffix)
        )
        save_options: dict[str, object] = {
            "format": output_format,
            "dpi": dpi,
            "bbox_inches": normalized_bbox if output_format == "eps" else "tight",
        }
        if requested_format == "tif-compressed":
            save_options["pil_kwargs"] = {"compression": "tiff_lzw"}
        if output_format == "eps" and normalized_orientation != "current":
            save_options["orientation"] = normalized_orientation
            save_options["papertype"] = paper_type.casefold()
        render_plans.append((output, save_options))
    created = tuple(output for output, _ in render_plans)
    try:
        if size is not None or position is not None:
            set_figure_size(figure, size, units=units, position=position)
        figure.set_facecolor(cast(Any, color))
        if figure_options:
            figure.set(**cast(dict[str, Any], dict(figure_options)))
        with staged_output_files(created) as staged:
            for temporary, (_, save_options) in zip(staged, render_plans, strict=True):
                figure.savefig(temporary, **cast(dict[str, Any], save_options))
    except BaseException:
        # Compare at each assignment: restoring one property can change another property.
        property_order = ("dpi", "size_inches", *original_properties)
        for name in dict.fromkeys(property_order):
            if name == "layout_engine":
                continue
            value = original_properties[name]
            if _figure_property_matches(getattr(figure, f"get_{name}")(), value):
                continue
            setter = getattr(figure, f"set_{name}")
            if name == "sketch_params" and value is not None:
                setter(*cast(tuple[float, float, float], value))
            else:
                setter(value)
        # set_layout_engine(None) reads global defaults. Preserve the exact saved engine
        # reference instead, including an explicitly disabled engine under other defaults.
        if figure.get_layout_engine() is not original_layout_engine:
            figure._layout_engine = original_layout_engine  # type: ignore[attr-defined]
        if (
            original_layout_engine is not None
            and original_layout_settings is not None
            and not _figure_property_matches(original_layout_engine.get(), original_layout_settings)
        ):
            original_layout_engine.set(**original_layout_settings)
        raise
    return created


def _figure_property_matches(current: object, saved: object) -> bool:
    """Compare a current figure property with its saved value, including numeric NaN.

    Parameters
    ----------
    current, saved : object
        Values returned by the same figure-property getter before and after export.

    Returns
    -------
    bool
        True for identical objects, equal ordinary values, or equal numeric arrays with
        NaN at the same positions. An unsupported comparison returns false.

    Notes
    -----
    Avoiding unchanged assignments prevents unnecessary property notifications. Numeric NaN
    must compare equal to itself for that purpose, although ordinary numeric equality rejects it.
    """
    if current is saved:
        return True
    if (
        isinstance(current, (float, np.floating))
        and isinstance(saved, (float, np.floating))
        and np.isnan(current)
        and np.isnan(saved)
    ):
        return True
    try:
        if isinstance(current, np.ndarray) and isinstance(saved, np.ndarray):
            return bool(np.array_equal(current, saved, equal_nan=True))
        return bool(current == saved)
    except (TypeError, ValueError):
        return False


def save_gif_video_3d_azimuth_rotation(
    figure: Figure,
    filename: str | Path,
    *,
    axes: Axes3D | None = None,
    initial_azimuth: float | None = None,
    camera_position: Sequence[float] | None = None,
    duration: float = 5.0,
    frames_per_second: float = 30.0,
    maximum_frame_count: int = 10_000,
    elevation: float | None = None,
    save_gif: bool = True,
    gif_options: Mapping[str, object] | Sequence[object] | None = None,
    save_video: bool = True,
    video_writer_profile: str = "Motion JPEG 2000",
    video_writer_options: Mapping[str, object] | Sequence[object] | None = None,
) -> Path | tuple[Path, ...]:
    """Save one full azimuth rotation of a 3-D axes as an animated image, a video, or both.

    The animated image uses the Graphics Interchange Format (GIF). The function captures
    successive camera views within the frame limit and restores the caller's view after
    success or failure.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure containing a 3-D axes.
    filename : path_like
        Base output filename.
    axes : Axes3D, optional
        Rotated axes; the first 3-D axes in ``figure`` is used when omitted.
    initial_azimuth, elevation : float, optional
        Starting camera angles in degrees.
    camera_position : sequence of float, optional
        Nonzero Cartesian camera vector overriding both angles.
    duration, frames_per_second : float
        Positive animation duration and frame rate.
    maximum_frame_count : int, default=10000
        Memory limit applied after rounding ``duration * frames_per_second``. GIF export
        stores every captured frame in memory before Pillow writes the animation.
    save_gif, save_video : bool
        Select at least one output type.
    gif_options, video_writer_options : mapping or name/value sequence
        Pillow GIF writer keywords and FFmpeg writer controls. The names are exact.
    video_writer_profile : str, default="Motion JPEG 2000"
        Compatibility profile determining extension and default codec. Motion JPEG 2000
        retains the ``.mj2`` suffix and uses an explicit QuickTime movie (MOV) container
        with the ``mjp2`` format brand. Explicit extra_args can override these encoder options.

    Returns
    -------
    pathlib.Path or tuple of pathlib.Path
        One path when a single format is created, otherwise GIF and video paths.

    Raises
    ------
    TypeError
        If output switches or writer options have unsupported types.
    ValueError
        If timing, axes, camera, writer settings, or destinations are invalid.
    RuntimeError
        If video was requested but FFmpeg is unavailable.

    Notes
    -----
    The original axes view is restored even if export fails. Requested media render to temporary
    output files before any destination is replaced. Handled rendering or commit failures
    preserve prior output bytes and remove newly created outputs, using
    :func:`designoptpy.core.io.outputs.staged_output_files`.

    The frame count is ``round(duration * frames_per_second)``. Frame ``k`` uses azimuth
    ``start + 360 * k / frame_count`` degrees. The last frame therefore stops one step before
    the start view, and a looping animation does not repeat a frame. The view keeps the
    original roll and vertical axis.

    The GIF options are the keywords of the Pillow GIF writer. ``loop`` is the number of
    repeats, and its default 0 loops forever. ``duration`` is the frame delay in milliseconds;
    its default is ``round(1000 / frames_per_second)``. Other options pass to Pillow unchanged.
    """

    if not save_gif and not save_video:
        raise ValueError("at least one of save_gif and save_video must be true")
    if not isinstance(save_gif, bool) or not isinstance(save_video, bool):
        raise TypeError("save_gif and save_video must be boolean")
    if (
        not np.isfinite(duration)
        or not np.isfinite(frames_per_second)
        or duration <= 0
        or frames_per_second <= 0
        or isinstance(maximum_frame_count, bool)
        or not isinstance(maximum_frame_count, int)
        or maximum_frame_count < 1
    ):
        raise ValueError("duration, frame rate, and maximum frame count must be positive")
    requested_frames = duration * frames_per_second
    if not np.isfinite(requested_frames):
        raise ValueError("frame count must be finite")
    frame_count = round(requested_frames)
    if not 1 <= frame_count <= maximum_frame_count:
        raise ValueError("rounded frame count must be between one and maximum_frame_count")
    for value, name in ((initial_azimuth, "initial_azimuth"), (elevation, "elevation")):
        if value is not None and not np.isfinite(value):
            raise ValueError(f"{name} must be finite or None")
    pillow_options = _option_mapping(gif_options, "gif_options")
    video_options = _option_mapping(video_writer_options, "video_writer_options")
    selected = axes
    if selected is None:
        selected = next((item for item in figure.axes if isinstance(item, Axes3D)), None)
    if selected is None:
        raise ValueError("figure does not contain a 3-D axes")
    if selected.figure is not figure:
        raise ValueError("axes must belong to figure")
    original_elevation, original_azimuth, original_roll = (
        selected.elev,
        selected.azim,
        selected.roll,
    )
    # Matplotlib accepts vertical_axis in view_init but provides no corresponding getter.
    # Preserve the stored selection to restore the original camera view.
    vertical_axis = ("x", "y", "z")[getattr(selected, "_vertical_axis", 2)]
    start_azimuth = original_azimuth if initial_azimuth is None else initial_azimuth
    target_elevation = original_elevation if elevation is None else elevation
    if camera_position is not None:
        camera = np.asarray(camera_position, dtype=float).reshape(-1)
        if camera.size != 3 or np.any(~np.isfinite(camera)) or np.all(camera == 0):
            raise ValueError("camera_position must contain three finite, nonzero coordinates")
        start_azimuth = degrees(atan2(float(camera[1]), float(camera[0])))
        target_elevation = degrees(
            atan2(float(camera[2]), hypot(float(camera[0]), float(camera[1])))
        )

    def update(frame: int) -> tuple[()]:
        """Set the selected axes view for the requested animation frame.

        Parameters
        ----------
        frame : int
            Frame index starting at zero mapped linearly over one full revolution.

        Returns
        -------
        tuple
            Empty graphics-object tuple because each frame redraws the complete view.
            Blitting, which redraws only changed image regions, is disabled.
        """
        selected.view_init(
            target_elevation,
            start_azimuth + 360 * frame / frame_count,
            roll=original_roll,
            vertical_axis=vertical_axis,
        )
        return ()

    # The animation module loads only for this export, as Pillow does below.
    from matplotlib.animation import FFMpegWriter, FuncAnimation, writers

    if save_video and not writers.is_available("ffmpeg"):
        raise RuntimeError("video export requires an FFmpeg executable available to Matplotlib")
    if save_gif:
        loop_value = pillow_options.pop("loop", 0)
        if isinstance(loop_value, bool) or not isinstance(loop_value, (int, np.integer)):
            raise TypeError("GIF loop count must be an integer")
        if loop_value < 0:
            raise ValueError("GIF loop count must be nonnegative")
        delay = pillow_options.pop("duration", round(1000 / frames_per_second))
        if not isinstance(delay, (int, float, np.integer, np.floating)):
            raise TypeError("GIF frame delay must be numeric")
        if not np.isfinite(delay) or delay <= 0:
            raise ValueError("GIF delay must be positive and finite")
    if save_video:
        profiles = {
            "mpeg-4": (".mp4", "h264"),
            "motion jpeg avi": (".avi", "mjpeg"),
            "motion jpeg 2000": (".mj2", "jpeg2000"),
            "uncompressed avi": (".avi", "rawvideo"),
            "archival": (".avi", "ffv1"),
        }
        profile = video_writer_profile.casefold()
        if profile not in profiles:
            raise ValueError(f"unsupported video_writer_profile {video_writer_profile!r}")
        extension, default_codec = profiles[profile]
        codec = str(video_options.pop("codec", default_codec))
        bitrate_value = video_options.pop("bitrate", -1)
        if not isinstance(bitrate_value, (int, np.integer)):
            raise TypeError("video bitrate must be an integer")
        bitrate = int(bitrate_value)
        metadata = cast(dict[str, str] | None, video_options.pop("metadata", None))
        extra_args = cast(list[str] | None, video_options.pop("extra_args", None))
        if profile == "motion jpeg 2000":
            inherited_args = rcParams["animation.ffmpeg_args"] if extra_args is None else extra_args
            extra_args = ["-f", "mov", "-brand", "mjp2", *inherited_args]
        dpi_value = video_options.pop("dpi", None)
        if dpi_value is not None and not isinstance(
            dpi_value, (int, float, np.integer, np.floating)
        ):
            raise TypeError("video dpi must be numeric or None")
        dpi = None if dpi_value is None else float(dpi_value)
        if video_options:
            raise ValueError(f"unsupported video_writer_options: {sorted(video_options)}")
    destination = Path(filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    created = tuple(
        output
        for output, enabled in (
            (destination.with_suffix(".gif"), save_gif),
            (destination.with_suffix(extension) if save_video else destination, save_video),
        )
        if enabled
    )
    frames: list[Image.Image] = []
    try:
        with staged_output_files(created) as staged:
            if save_gif:
                from PIL import Image

                for frame in range(frame_count):
                    update(frame)
                    figure.canvas.draw()
                    canvas = cast(Any, figure.canvas)
                    with Image.fromarray(np.asarray(canvas.buffer_rgba()).copy()) as image:
                        frames.append(image.convert("P", palette=Image.Palette.ADAPTIVE))
                frames[0].save(
                    staged[0],
                    save_all=True,
                    append_images=frames[1:],
                    duration=delay,
                    loop=int(cast(Any, loop_value)),
                    **cast(dict[str, Any], pillow_options),
                )
            if save_video:
                writer = FFMpegWriter(
                    fps=cast(Any, float(frames_per_second)),
                    codec=codec,
                    bitrate=bitrate,
                    metadata=metadata,
                    extra_args=extra_args,
                )
                animation = FuncAnimation(figure, update, frames=frame_count, blit=False)
                animation.save(staged[-1], writer=writer, dpi=dpi)
    finally:
        for frame_image in frames:
            frame_image.close()
        selected.view_init(
            original_elevation, original_azimuth, roll=original_roll, vertical_axis=vertical_axis
        )
    return created[0] if len(created) == 1 else created


def _option_mapping(
    value: Mapping[str, object] | Sequence[object] | None,
    name: str,
) -> dict[str, object]:
    """Convert a mapping or a name/value sequence to one dictionary.

    Parameters
    ----------
    value : mapping, sequence, or None
        Dictionary-like options, an ordered sequence ``(name1, value1, name2, value2, ...)``,
        or None for no options.
    name : str
        Argument name used in errors.

    Returns
    -------
    dict
        New dictionary of the options. For a sequence, a repeated name keeps its last value.

    Raises
    ------
    ValueError
        If a sequence has an odd length or a name that is not text.
    TypeError
        If ``value`` is text or another type that is neither a mapping nor a sequence.
    """

    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        items = tuple(value)
        if len(items) % 2 or not all(isinstance(item, str) for item in items[::2]):
            raise ValueError(f"{name} must contain name/value pairs")
        return {cast(str, key): option for key, option in zip(items[::2], items[1::2], strict=True)}
    raise TypeError(f"{name} must be a mapping or name/value sequence")
