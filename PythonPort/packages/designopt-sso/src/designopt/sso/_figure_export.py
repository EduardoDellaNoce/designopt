# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Save batch and individual figures within selected output folders.

The exporter resolves the requested file formats before it saves. Apply formatting before
saving. If closing is requested, the exporter closes figures after all requested saves succeed.
The shared exporter keeps output paths under the selected save folder.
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

    ``save_options`` may carry a ``"formats"`` entry (an iterable of format suffixes, or a
    single suffix string) requesting more than one saved file per figure. It defaults to
    ``("png",)`` and is not forwarded to :meth:`Figure.savefig`. An iterable is a collection
    whose entries Python can read one at a time.

    Closing the figure releases its graphical resources. This is resource cleanup; only close when
    the caller requests it.

    A save never replaces an existing file: an occupied name receives the suffix ``_1``,
    ``_2``, and so on. Path parts ``.`` and ``..`` and characters that Windows forbids in file
    names become ``_``.

    Parameters
    ----------
    figures : list[Figure]
        Figures returned to the caller; ``figure`` is appended once.
    figure : Figure
        Figure to retain and save.
    save_folder : Path | None
        Export root, or ``None`` to save nothing.
    relative_name : str
        File name without suffix, relative to ``save_folder``; ``/`` separates folders.
    close_after_saving : bool
        If True, close the figure through pyplot after saving.
    save_options : PlotOptions
        Keywords for :meth:`Figure.savefig`, plus the optional ``"formats"`` entry.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If no format is given, a format is not supported by the figure canvas, or the output
        path resolves outside ``save_folder``.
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
