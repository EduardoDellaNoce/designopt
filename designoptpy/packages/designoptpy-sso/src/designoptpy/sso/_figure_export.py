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

from designoptpy.core.choices import parse_choice
from designoptpy.core.plotting.figures import FIGURE_FILE_SUFFIX, save_figure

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

    The figure is saved through :func:`designoptpy.core.plotting.figures.save_figure`: raster
    images at :data:`designoptpy.core.plotting.style.RASTER_DPI` (200 dots per inch) unless
    ``save_options`` gives ``"dpi"``, the whole figure without a tight crop unless
    ``save_options`` gives ``"bbox_inches"``, and the editable figure file
    ``<name>.pickle.gz`` next to the images.

    ``save_options`` may carry a ``"formats"`` entry (an iterable of format suffixes, or a
    single suffix string) requesting more than one saved file per figure. It defaults to
    ``("png",)`` and is not forwarded to :meth:`Figure.savefig`. An iterable is a collection
    whose entries Python can read one at a time. A ``"pickle_file"`` entry set to False
    leaves out the editable figure file; it is not forwarded either.

    Closing the figure releases its graphical resources. This is resource cleanup; only close when
    the caller requests it.

    A save never replaces an existing file: when any file of the figure would replace one,
    all its files receive the suffix ``_1``, ``_2``, and so on. Path parts ``.`` and ``..``
    and characters that Windows forbids in file names become ``_``.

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
        Keywords for :meth:`Figure.savefig`, plus the optional ``"formats"`` and
        ``"pickle_file"`` entries.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If no format is given, a format is not supported by the figure canvas, or the output
        path resolves outside ``save_folder``.

    Warns
    -----
    UserWarning
        If the figure cannot be pickled; the images are still saved.
    """
    if not any(item is figure for item in figures):
        figures.append(figure)
    if save_folder is None:
        return
    remaining = dict(save_options)
    formats = remaining.pop("formats", "png")
    pickle_file = bool(remaining.pop("pickle_file", True))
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
    # Format names follow the choice-name rule of designoptpy.core.choices; a leading dot is
    # removed first, as save_figure does.
    supported = tuple(sorted(figure.canvas.get_supported_filetypes()))
    suffixes = tuple(
        parse_choice(str(format_name).lstrip("."), supported, name="save format")
        for format_name in format_values
    )
    endings = tuple(f".{suffix}" for suffix in suffixes) + (
        (FIGURE_FILE_SUFFIX,) if pickle_file else ()
    )
    base = (root / safe_name).resolve()
    if not base.is_relative_to(root):
        raise ValueError("figure output must remain within save_folder")
    # One free name for all files of the figure, so its image and figure files match.
    name = base.name
    counter = 1
    while any(base.with_name(name + ending).exists() for ending in endings):
        name = f"{base.name}_{counter}"
        counter += 1
    # The placeholder suffix keeps dots inside the name: save_figure replaces only it.
    save_figure(
        figure,
        base.with_name(f"{name}.{suffixes[0]}"),
        formats=suffixes,
        savefig_options={"bbox_inches": None, **remaining},
        pickle_file=pickle_file,
    )
    if close_after_saving:
        plt.close(figure)
