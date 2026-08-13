"""Object-local figure formatting and portable export.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure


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
