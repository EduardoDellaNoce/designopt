"""Object-local figure formatting and portable export.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure
from matplotlib.legend import Legend
from matplotlib.text import Text
from mpl_toolkits.mplot3d.axes3d import Axes3D


def style_axes(axes: Axes, *, font_size: float = 11.0, grid: bool = True) -> Axes:
    """Format one axes without changing Matplotlib global defaults."""
    axes.tick_params(labelsize=font_size)
    axes.xaxis.label.set_fontsize(font_size)
    axes.yaxis.label.set_fontsize(font_size)
    axes.title.set_fontsize(font_size + 1)
    axes.grid(grid, alpha=0.25)
    legend = axes.get_legend()
    if legend is not None:
        for text in legend.get_texts():
            text.set_fontsize(font_size)
    return axes


def activate_graphics_object(graphics_object: Artist | Axes | Figure) -> Artist | Axes | Figure:
    """Request a redraw of the supplied graphics object's owning figure.

    Matplotlib intentionally has no portable operating-system window-focus API;
    redrawing the owning canvas is the deterministic headless-safe equivalent.
    """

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
    text_font_size: float = 11.0,
    axes_font_size: float = 11.0,
    label_font_size: float = 13.0,
    title_font_size: float = 13.0,
    legend_font_size: float = 11.0,
    use_minimum_font_size: bool = True,
) -> Figure:
    """Apply consistent text sizes throughout one figure without global state."""

    sizes = np.asarray(
        [text_font_size, axes_font_size, label_font_size, title_font_size, legend_font_size]
    )
    if np.any(~np.isfinite(sizes)) or np.any(sizes <= 0):
        raise ValueError("font sizes must be finite and positive")

    def apply(text: Text, size: float) -> None:
        text.set_fontsize(max(float(text.get_fontsize()), size) if use_minimum_font_size else size)

    for text in figure.findobj(match=Text):
        apply(text, text_font_size)
    for axes in figure.axes:
        axes.tick_params(labelsize=axes_font_size)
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
    """Create a legend from valid, nonempty handle/label pairs."""

    if len(handles) != len(labels):
        raise ValueError("handles and labels must have equal lengths")
    pairs = [
        (handle, label)
        for handle, label in zip(handles, labels, strict=True)
        if handle is not None and label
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
) -> Figure:
    """Set figure width and height using inches, centimetres, millimetres, or pixels."""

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
    return figure


def save_figure(
    figure: Figure,
    path: str | Path,
    *,
    formats: Iterable[str] = ("png",),
    dpi: int = 150,
    transparent: bool = False,
) -> tuple[Path, ...]:
    """Save a figure in explicit portable formats and return created paths."""
    destination = Path(path)
    supported = {"png", "pdf", "svg", "eps", "jpg", "jpeg", "tif", "tiff"}
    normalized = tuple(item.lower().lstrip(".") for item in formats)
    invalid = set(normalized) - supported
    if invalid:
        raise ValueError(f"unsupported figure formats: {sorted(invalid)}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for format_name in normalized:
        output = destination.with_suffix(f".{format_name}")
        figure.savefig(
            output,
            format=format_name,
            dpi=dpi,
            transparent=transparent,
            bbox_inches="tight",
        )
        created.append(output)
    return tuple(created)


def save_print_figure(
    figure: Figure,
    filename: str | Path,
    *,
    units: str = "centimeters",
    size: Sequence[float] | None = None,
    color: object = "white",
    print_format: Iterable[str] = ("png",),
    resolution: int | None = None,
    content_type: str = "auto",
    page_layout: str = "figure",
) -> tuple[Path, ...]:
    """Export a figure with portable size, format, resolution, and layout options."""

    if size is not None:
        set_figure_size(figure, size, units=units)
    if content_type.casefold() not in {"auto", "image", "vector"}:
        raise ValueError("content_type must be 'auto', 'image', or 'vector'")
    if page_layout.casefold() not in {"figure", "full-page"}:
        raise ValueError("page_layout must be 'figure' or 'full-page'")
    figure.set_facecolor(cast(Any, color))
    return save_figure(
        figure,
        filename,
        formats=print_format,
        dpi=round(figure.dpi) if resolution is None else resolution,
    )


def save_gif_video_3d_azimuth_rotation(
    figure: Figure,
    filename: str | Path,
    *,
    axes: Axes3D | None = None,
    duration: float = 5.0,
    frames_per_second: float = 30.0,
    maximum_frame_count: int = 10_000,
    elevation: float | None = None,
) -> Path:
    """Save a full-azimuth rotation of a 3-D axes as an animated GIF."""

    if duration <= 0 or frames_per_second <= 0 or maximum_frame_count < 1:
        raise ValueError("duration, frame rate, and maximum frame count must be positive")
    selected = axes
    if selected is None:
        selected = next((item for item in figure.axes if isinstance(item, Axes3D)), None)
    if selected is None:
        raise ValueError("figure does not contain a 3-D axes")
    frame_count = min(maximum_frame_count, max(1, round(duration * frames_per_second)))
    original_elevation, original_azimuth = selected.elev, selected.azim
    target_elevation = original_elevation if elevation is None else elevation

    def update(frame: int) -> tuple[()]:
        selected.view_init(target_elevation, original_azimuth + 360 * frame / frame_count)
        return ()

    output = Path(filename).with_suffix(".gif")
    output.parent.mkdir(parents=True, exist_ok=True)
    animation = FuncAnimation(figure, update, frames=frame_count, blit=False)
    try:
        animation.save(output, writer=PillowWriter(fps=max(1, round(frames_per_second))))
    finally:
        selected.view_init(original_elevation, original_azimuth)
    return output
