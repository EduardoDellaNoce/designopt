"""Format individual figures and export graphics in portable formats.

Apply text, size, legend, and view controls to caller-supplied objects. Temporary output files
preserve completed destinations when rendering fails. Saved property values restore views after
animation or export.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from math import atan2, degrees, hypot
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from matplotlib import rcParams
from matplotlib.animation import FFMpegWriter, FuncAnimation, writers
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure, SubFigure
from matplotlib.legend import Legend
from matplotlib.text import Text
from mpl_toolkits.mplot3d.axes3d import Axes3D

from designopt.core.io.outputs import staged_output_files
from designopt.core.resources import ResourceBudgetPolicy

if TYPE_CHECKING:
    from PIL import Image


def style_axes(axes: Axes, *, font_size: float = 11.0, grid: bool = True) -> Axes:
    """Format the supplied axes using local properties.

    Local changes preserve Matplotlib global defaults and other figures.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes to modify.
    font_size : float, default=11.0
        Base point size for ticks, labels, and legend.
    grid : bool, default=True
        Whether to show the axes grid.

    Returns
    -------
    matplotlib.axes.Axes
        The same modified axes.

    Set tick and label sizes and increase the title size. Apply the optional translucent grid
    and resize existing legend text. Return the same axes so the caller can pass it to another
    operation.
    """
    axes.tick_params(labelsize=font_size)
    axes.xaxis.label.set_fontsize(font_size)
    axes.yaxis.label.set_fontsize(font_size)
    axes.title.set_fontsize(font_size + 1)
    axes.grid(True, alpha=0.25) if grid else axes.grid(False)
    legend = axes.get_legend()
    if legend is not None:
        for text in legend.get_texts():
            text.set_fontsize(font_size)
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
    text_font_size: float = 11.0,
    axes_font_size: float = 11.0,
    label_font_size: float = 13.0,
    title_font_size: float = 13.0,
    legend_font_size: float = 11.0,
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
    text_font_size : float, default=11.0
        Positive size in points applied to general text objects.
    axes_font_size : float, default=11.0
        Positive tick-label size in points.
    label_font_size : float, default=13.0
        Positive axis-label size in points.
    title_font_size : float, default=13.0
        Positive axes-title size in points.
    legend_font_size : float, default=11.0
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
    Visit existing text objects, then apply category sizes to ticks, labels, titles, and legends.
    With use_minimum_font_size=True, take the larger of the stored and requested sizes.
    The latex and tex settings enable Matplotlib's math parsing; none disables it.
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
        """
        text.set_fontsize(max(float(text.get_fontsize()), size) if use_minimum_font_size else size)
        text.set_parse_math(normalized_interpreter != "none")

    for text in figure.findobj(match=Text):
        apply(text, text_font_size)
    for axes in figure.axes:
        if not use_minimum_font_size:
            axes.tick_params(labelsize=axes_font_size)
        for axis in (axes.xaxis, axes.yaxis, *([axes.zaxis] if hasattr(axes, "zaxis") else [])):
            for label in axis.get_ticklabels(which="both"):
                apply(label, axes_font_size)
        apply(axes.xaxis.label, label_font_size)
        apply(axes.yaxis.label, label_font_size)
        if hasattr(axes, "zaxis"):
            apply(axes.zaxis.label, label_font_size)
        apply(axes.title, title_font_size)
        legend = axes.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                apply(text, legend_font_size)
    return figure


def legend_valid(
    axes: Axes,
    handles: Sequence[Artist | None],
    labels: Sequence[str],
    **legend_options: object,
) -> Legend | None:
    """Create a legend from attached graphics objects (Matplotlib artists) with nonempty labels.

    Discard absent or removed graphics objects so the legend represents visible entries.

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

    Omit detached artists, ``None`` artists, and empty labels. If no valid pair remains, return
    ``None``. Otherwise, pass ``legend_options`` to :meth:`matplotlib.axes.Axes.legend`.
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


def set_figure_size(
    figure: Figure,
    size: Sequence[float],
    *,
    units: str = "inches",
    position: Sequence[float] | None = None,
) -> Figure:
    """Set a figure's physical size and, when supported, its window position.

    Pixel sizes use the figure's dots-per-inch (DPI) setting to convert to physical dimensions.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to resize.
    size : sequence of float
        Positive width and height.
    units : str, default="inches"
        Inches, centimetres, millimetres, or pixels.
    position : sequence of float, optional
        graphical user interface (GUI)-window x/y location in the same units.

    Returns
    -------
    matplotlib.figure.Figure
        The same modified figure.

    Raises
    ------
    ValueError
        If size or position has an invalid shape or finite range, or units is unsupported.

    Provide positive width and height in inches, centimetres, millimetres, or pixels through
    ``size``. Pixel conversion uses the figure's dots-per-inch (DPI) setting. Provide x and y
    window coordinates in the same units through ``position``. If the selected Matplotlib
    display implementation supports window movement, apply the position. Return the same figure.
    """

    values = np.asarray(size, dtype=float).reshape(-1)
    if values.size != 2 or np.any(~np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("size must contain two positive finite values")
    unit = units.casefold()
    if unit in {"inch", "inches", "in"}:
        inches = values
    elif unit in {"centimeter", "centimeters", "centimetre", "centimetres", "cm"}:
        inches = values / 2.54
    elif unit in {"millimeter", "millimeters", "millimetre", "millimetres", "mm"}:
        inches = values / 25.4
    elif unit in {"pixel", "pixels", "px"}:
        inches = values / figure.dpi
    else:
        raise ValueError("unsupported figure-size units")
    figure.set_size_inches(float(inches[0]), float(inches[1]), forward=True)
    if position is not None:
        _set_figure_position(figure, position, units)
    return figure


def _set_figure_position(
    figure: Figure,
    position: Sequence[float],
    units: str,
) -> None:
    """Set the graphical user interface (GUI) window position when the backend supports movement.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure whose canvas manager may expose a GUI window.
    position : sequence of float
        Two finite window coordinates in the requested units.
    units : str
        Inches, centimetres, millimetres, or pixels.

    Raises
    ------
    ValueError
        If coordinates or units are invalid.

    Notes
    -----
    Convert physical lengths using the figure's dots per inch (DPI), then use the available
    window movement method. Noninteractive canvases have no movable window and remain unchanged.
    """

    location = np.asarray(position, dtype=float).reshape(-1)
    if location.size != 2 or np.any(~np.isfinite(location)):
        raise ValueError("position must contain two finite values")
    unit = units.casefold()
    if unit in {"inch", "inches", "in"}:
        pixels = location * figure.dpi
    elif unit in {"centimeter", "centimeters", "centimetre", "centimetres", "cm"}:
        pixels = location / 2.54 * figure.dpi
    elif unit in {"millimeter", "millimeters", "millimetre", "millimetres", "mm"}:
        pixels = location / 25.4 * figure.dpi
    elif unit in {"pixel", "pixels", "px"}:
        pixels = location
    else:
        raise ValueError("unsupported figure-position units")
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

    Render every format to temporary files before replacing any destination.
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
    retain backups as documented by :func:`designopt.core.io.outputs.staged_output_files`. The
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
    renderer: str | None = None,
    paper_type: str = "A4",
    paper_position_mode: str = "manual",
    paper_orientation: str = "current",
    print_format: Iterable[str] = ("png",),
    resolution: int | None = None,
    content_type: str = "auto",
    page_layout: str = "figure",
    eps_level: int = 3,
    eps_preview: bool = True,
    eps_bounding_box: str = "tight",
    eps_color_space: str = "rgb",
    figure_options: Mapping[str, object] | None = None,
) -> tuple[Path, ...]:
    """Save a figure using supported portable print controls.

    Validate controls before changing the figure. After a failed export, restore figure size,
    background color, and properties selected through ``figure_options``. Preserve completed files.
    Supported graphical user interface (GUI) window movement can remain after failure.
    Successful exports retain the selected figure settings.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure modified and exported.
    filename : path_like
        Base destination filename; each requested format replaces its suffix.
    units : str, default="centimeters"
        Physical unit used when applying ``size`` or ``position``.
    size : sequence of float, optional
        Two positive physical figure dimensions.
    position : sequence of float, optional
        Two-value physical graphical user interface (GUI)-window origin.
    color : color-like, default="white"
        Figure background color applied before export.
    renderer : {"auto"}, optional
        Portable automatic renderer; nondefault requests are rejected.
    paper_type : str, default="A4"
        Nonempty paper name used for oriented Encapsulated PostScript (EPS) output.
    paper_position_mode : {"manual", "auto"}, default="manual"
        Only ``"manual"`` is supported through this portable interface.
    paper_orientation : {"current", "portrait", "landscape"}, default="current"
        Orientation used for EPS output when not ``"current"``.
    print_format : iterable of str, default=("png",)
        Requested portable raster/vector formats. Case and leading dots are ignored.
    resolution : int, optional
        Pixel-image dots per inch (DPI); ``None`` or zero uses the current figure DPI.
    content_type, page_layout : str
        Only ``"auto"`` content and ``"figure"`` layout are supported.
    eps_level : {2, 3}, default=3
        Nondefault language-level requests are rejected.
    eps_preview : bool, default=True
        Nondefault preview requests are rejected.
    eps_bounding_box : {"tight", "loose"}, default="tight"
        Bounding-box mode used for EPS output.
    eps_color_space : {"rgb", "cmyk"}, default="rgb"
        Nondefault color-space requests are rejected.
    figure_options : mapping, optional
        Properties applied through :meth:`Figure.set` before saving.

    Returns
    -------
    tuple of pathlib.Path
        Created output paths in de-duplicated format order.

    Raises
    ------
    TypeError
        If eps_preview is not Boolean.
    ValueError
        If an option or destination is invalid or requests an unsupported portable control.
    OSError
        If filesystem staging or replacement fails.
    BaseExceptionGroup
        If recovery or temporary-file cleanup also fails.

    Notes
    -----
    Nondefault renderer, content type, page layout, paper-position mode, EPS language level,
    preview and color-space requests are rejected because Matplotlib cannot implement those
    controls through this application programming interface (API). Matplotlib format, DPI,
    bounding-box and EPS orientation controls affect the exported file. Reopenable figure files and
    Enhanced Metafile (EMF) saved files are intentionally not created. All formats render to
    temporary files before committing completed outputs. Handled rendering or commit failures
    preserve prior destination bytes and remove newly created outputs. Recovery failures retain
    backups as described by :func:`designopt.core.io.outputs.staged_output_files`. A failed
    export restores figure size, background color, and properties selected through
    ``figure_options``. Supported GUI window movement can remain after export failure.
    The exporter stores those property values for recovery but does not store the GUI window
    position.
    """

    normalized_content = content_type.casefold()
    if normalized_content not in {"auto", "image", "vector"}:
        raise ValueError("content_type must be 'auto', 'image', or 'vector'")
    normalized_layout = page_layout.casefold().replace("full-page", "fillpage")
    if normalized_layout not in {"figure", "bestfit", "fillpage"}:
        raise ValueError("page_layout must be 'figure', 'bestfit', or 'fillpage'")
    normalized_orientation = paper_orientation.casefold()
    if normalized_orientation not in {"current", "portrait", "landscape"}:
        raise ValueError("paper_orientation must be 'current', 'portrait', or 'landscape'")
    if paper_position_mode.casefold() not in {"manual", "auto"}:
        raise ValueError("paper_position_mode must be 'manual' or 'auto'")
    if not isinstance(paper_type, str) or not paper_type:
        raise ValueError("paper_type must be nonempty text")
    if renderer is not None:
        normalized_renderer = renderer.casefold()
        if normalized_renderer not in {"auto", "agg", "opengl", "painters"}:
            raise ValueError("renderer is not supported")
        if normalized_content != "auto":
            raise ValueError("renderer and a non-auto content_type cannot be combined")
    if resolution is not None and (
        isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 0
    ):
        raise ValueError("resolution must be a nonnegative integer or None")
    if eps_level not in {2, 3}:
        raise ValueError("eps_level must be 2 or 3")
    if not isinstance(eps_preview, bool):
        raise TypeError("eps_preview must be boolean")
    normalized_bbox = eps_bounding_box.casefold()
    if normalized_bbox not in {"tight", "loose"}:
        raise ValueError("eps_bounding_box must be 'tight' or 'loose'")
    normalized_color_space = eps_color_space.casefold()
    if normalized_color_space not in {"rgb", "cmyk"}:
        raise ValueError("eps_color_space must be 'rgb' or 'cmyk'")

    aliases = {
        "jpeg": "jpg",
        "tiff": "tif",
        "tiff-compressed": "tif-compressed",
    }
    print_values = (print_format,) if isinstance(print_format, str) else tuple(print_format)
    normalized_formats = tuple(str(item).casefold().lstrip(".") for item in print_values)
    requested = tuple(aliases.get(item, item) for item in normalized_formats)
    supported = {"jpg", "png", "tif", "tif-compressed", "pdf", "eps", "eps-b&w", "svg"}
    invalid = set(requested) - supported
    if invalid:
        raise ValueError(f"unsupported figure formats: {sorted(invalid)}")
    requested = tuple(dict.fromkeys(requested))
    if "eps-b&w" in requested:
        raise ValueError("eps-b&w is unsupported; supply grayscale artist colors and request eps")
    if normalized_layout != "figure" and "pdf" not in requested:
        raise ValueError("page_layout bestfit and fillpage require PDF output")
    has_eps = bool({"eps", "eps-b&w"}.intersection(requested))
    eps_changed = (
        eps_level != 3
        or not eps_preview
        or normalized_bbox != "tight"
        or normalized_color_space != "rgb"
    )
    if eps_changed and not has_eps:
        raise ValueError("EPS-specific options require EPS output")
    if normalized_color_space == "cmyk" and "eps-b&w" in requested:
        raise ValueError("CMYK cannot be combined with black-and-white EPS output")
    if not requested:
        raise ValueError("at least one print format is required")

    unsupported = {
        "renderer": renderer is not None and renderer.casefold() != "auto",
        "content_type": normalized_content != "auto",
        "page_layout": normalized_layout != "figure",
        "paper_position_mode": paper_position_mode.casefold() != "manual",
        "eps_level": eps_level != 3,
        "eps_preview": not eps_preview,
        "eps_color_space": normalized_color_space != "rgb",
    }
    for name, changed in unsupported.items():
        if changed:
            raise ValueError(f"{name} is unsupported by the portable exporter")
    if not np.all(np.isfinite(to_rgba(cast(Any, color)))):
        raise ValueError("color must contain finite channels")

    destination = Path(filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    dpi = round(figure.dpi) if resolution in {None, 0} else resolution
    original_size = figure.get_size_inches().copy()
    original_color = figure.get_facecolor()
    original_properties = {
        name: getattr(figure, f"get_{name}")() for name in (figure_options or {})
    }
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
        if size is not None:
            set_figure_size(figure, size, units=units, position=position)
        elif position is not None:
            _set_figure_position(figure, position, units)
        figure.set_facecolor(cast(Any, color))
        if figure_options:
            figure.set(**cast(dict[str, Any], dict(figure_options)))
        with staged_output_files(created) as staged:
            for temporary, (_, save_options) in zip(staged, render_plans, strict=True):
                figure.savefig(temporary, **cast(dict[str, Any], save_options))
    except BaseException:
        figure.set_size_inches((float(original_size[0]), float(original_size[1])))
        figure.set_facecolor(original_color)
        figure.set(**original_properties)
        raise
    return created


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
    resource_policy: ResourceBudgetPolicy | None = None,
    elevation: float | None = None,
    save_gif: bool = True,
    gif_writer_options: Mapping[str, object] | Sequence[object] | None = None,
    save_video: bool = True,
    video_writer_profile: str = "Motion JPEG 2000",
    video_writer_options: Mapping[str, object] | Sequence[object] | None = None,
) -> Path | tuple[Path, ...]:
    """Save a full azimuth rotation as an animated Graphics Interchange Format (GIF) file, video,
    or both.

    Capture successive camera views within the frame and storage limits. Restore the caller's
    view after success or failure.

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
        Safety limit applied after rounding ``duration * frames_per_second``.
    resource_policy : ResourceBudgetPolicy, optional
        Limits predictable GIF frame storage before capture. The default permits at most 512
        mebibytes (MiB) of estimated frame bytes allocated here. Allocations in the canvas
        (drawing surface), renderer (drawing implementation), encoder (file writer), and
        FFmpeg child process are excluded.
    save_gif, save_video : bool
        Select at least one output type.
    gif_writer_options, video_writer_options : mapping or name/value sequence
        Pillow and FFmpeg writer controls.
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
    OverflowError
        If predictable GIF frame storage exceeds resource_policy.
    RuntimeError
        If video was requested but FFmpeg is unavailable.

    Notes
    -----
    The original axes view is restored even if export fails. Requested media render to temporary
    output files before any destination is replaced. Handled rendering or commit failures
    preserve prior output bytes and remove newly created outputs, using
    :func:`designopt.core.io.outputs.staged_output_files`.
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
    gif_options = _option_mapping(gif_writer_options, "gif_writer_options")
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
    # Matplotlib accepts vertical_axis in view_init but provides no corresponding
    # getter.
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

    policy = resource_policy or ResourceBudgetPolicy()
    width, height = figure.canvas.get_width_height()
    if save_gif:
        policy.estimate_allocation(
            frame_count, width, height, item_size=4, copies=2, operation="GIF frame storage"
        )
    if save_video and not writers.is_available("ffmpeg"):
        raise RuntimeError("video export requires an FFmpeg executable available to Matplotlib")
    if save_gif:
        pillow_options = {str(name).casefold(): value for name, value in gif_options.items()}
        loop_value = pillow_options.pop("loopcount", pillow_options.pop("loop", 0))
        if loop_value == np.inf:
            loop_value = 0
        if not isinstance(loop_value, (int, float, np.integer, np.floating)):
            raise TypeError("GIF loop count must be numeric")
        delay_seconds = pillow_options.pop("delaytime", None)
        delay = pillow_options.pop("duration", round(1000 / frames_per_second))
        if delay_seconds is not None:
            delay = float(cast(Any, delay_seconds)) * 1000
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
    """Convert dictionary-like options or ordered name/value pairs into one checked
    dictionary.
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
