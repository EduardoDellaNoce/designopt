"""Save batch and individual figures within selected output folders.

Resolve requested formats before saving. Apply formatting before saving.
If closing is requested, close figures after all requested saves succeed.
The shared exporter keeps output paths under the selected save folder.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

type PlotOptions = Mapping[str, Any]


def _retain_figure(
    figures: list[Figure],
    figure: Figure,
    save_folder: Path | None,
    relative_name: str,
    close_after_saving: bool,
    save_options: PlotOptions,
) -> None:
    """Retain, optionally save, and optionally close one figure.

    ``save_options`` may carry a ``"formats"`` entry (an iterable of format
    suffixes, or a single suffix string) requesting more than one saved
    file per figure. It defaults
    to ``("png",)`` and is not forwarded to :meth:`Figure.savefig`.
    An iterable is a collection whose entries Python can read one at a time.

    Closing the figure releases its graphical resources. This is resource cleanup; only close when
    the caller requests it.
    """
    if not any(item is figure for item in figures):
        figures.append(figure)
    if save_folder is None:
        return
    remaining = dict(save_options)
    formats = remaining.pop("formats", "png")
    format_values = (formats,) if isinstance(formats, str) else tuple(formats)
    if not format_values:
        raise ValueError("at least one save format is required")
    root = save_folder.resolve()
    safe_name = Path(
        *[
            "_" if part in {".", ".."} else re.sub(r'[<>:"|?*\x00-\x1f]', "_", part)
            for part in relative_name.replace("\\", "/").split("/")
            if part
        ]
    )
    for format_name in format_values:
        suffix = str(format_name).lower().lstrip(".")
        if suffix not in figure.canvas.get_supported_filetypes():
            raise ValueError("unsupported save format")
        output = (root / f"{safe_name}.{suffix}").resolve()
        if not output.is_relative_to(root):
            raise ValueError("figure output must remain within save_folder")
        counter = 1
        original = output
        while output.exists():
            output = original.with_name(f"{original.stem}_{counter}{original.suffix}")
            counter += 1
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, **remaining)
    if close_after_saving:
        plt.close(figure)
