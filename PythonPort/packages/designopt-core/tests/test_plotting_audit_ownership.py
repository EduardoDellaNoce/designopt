"""Check figure exports, local formatting, and packaged palette data.

Controlled options and failures verify observable files, figure properties, and independent
returned color arrays.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Iterator
from pathlib import Path

import pytest
from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.testing import assert_allclose
from PIL import Image

from designopt.core.plotting import (
    format_figure_text,
    save_figure,
    save_gif_video_3d_azimuth_rotation,
    save_print_figure,
    style_axes,
)
from designopt.core.plotting.colors import colormap_viridis


@pytest.fixture
def figure() -> Iterator[Figure]:
    """Supply a noninteractive figure and release its artists after success or failure."""
    owned = Figure()
    FigureCanvasAgg(owned)
    try:
        yield owned
    finally:
        owned.clear()
        plt.close(owned)


def test_unsupported_monochrome_export_raises_before_writing(
    figure: Figure, tmp_path: Path
) -> None:
    """An unsupported monochrome request cannot silently produce colored Encapsulated PostScript
    (EPS).
    """
    figure.subplots().plot([0, 1], color="red")
    with pytest.raises(ValueError, match="eps-b&w"):
        save_print_figure(figure, tmp_path / "plot", print_format=["eps-b&w"])
    assert not list(tmp_path.iterdir())


def test_axes_grid_disable_and_minimum_tick_sizes_are_honored(figure: Figure) -> None:
    """Disable grids while preserving controlled ticks and larger tick text.

    A minimum font size raises small text without removing ticks or shrinking
    existing labels.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Noninteractive figure owned by the restoring fixture.
    """
    axis = figure.subplots()
    axis.set_xticks([0.0, 0.5, 1.0])
    axis.set_yticks([-1.0, 0.0, 1.0])
    axis.grid(True)
    style_axes(axis, grid=False)
    assert not any(line.get_visible() for line in axis.get_xgridlines())
    assert not any(line.get_visible() for line in axis.get_ygridlines())
    axis.tick_params(labelsize=20)
    format_figure_text(figure, axes_font_size=11, use_minimum_font_size=True)
    assert_allclose(axis.get_xticks(), [0.0, 0.5, 1.0], atol=1e-12)
    assert_allclose(axis.get_yticks(), [-1.0, 0.0, 1.0], atol=1e-12)
    for labels in (axis.get_xticklabels(), axis.get_yticklabels()):
        assert labels
        assert all(label.get_visible() and label.get_fontsize() >= 20 for label in labels)


def test_export_savefig_overrides_and_rotation_restore_camera(
    figure: Figure, tmp_path: Path
) -> None:
    """Matplotlib savefig options override defaults and rotation leaves the camera intact."""
    figure.set_size_inches(2, 2)
    axis = figure.add_subplot(projection="3d")
    axis.plot([0, 1], [0, 1], [0, 1])
    axis.view_init(15, 25, roll=30, vertical_axis="x")
    projection = axis.get_proj().copy()
    save_figure(
        figure,
        tmp_path / "static",
        formats=["png"],
        savefig_options={"bbox_inches": None, "dpi": 60},
    )
    image = plt.imread(tmp_path / "static.png")
    assert image.shape[:2] == (120, 120)
    save_gif_video_3d_azimuth_rotation(
        figure,
        tmp_path / "rotating",
        duration=1,
        frames_per_second=1,
        save_video=False,
        gif_writer_options={"delaytime": 1.0},
    )
    assert_allclose(axis.get_proj(), projection, atol=1e-12)


def test_hidden_rotation_capture_preserves_borrowed_figure_selection(tmp_path: Path) -> None:
    """Capture a hidden figure without selecting or showing its window.

    Drawing the supplied canvas keeps capture independent of pyplot's current figure.
    The controlled canvas checks visibility during capture, before any cleanup runs.
    """

    class HiddenCanvas(FigureCanvasAgg):
        """Reject drawing after the exporter changes the figure's hidden state."""

        def draw(self) -> None:
            """Draw only while the borrowed figure stays hidden."""
            if self.figure.get_visible():
                raise RuntimeError("visible capture")
            super().draw()

    caller, caller_axes = plt.subplots()
    caller_line = caller_axes.plot([0, 1], [2, 3])[0]
    figure = Figure(figsize=(2, 2), visible=False)
    HiddenCanvas(figure)
    axis = figure.add_subplot(projection="3d")
    axis.plot([0, 1], [0, 1], [0, 1])
    try:
        output = save_gif_video_3d_azimuth_rotation(
            figure,
            tmp_path / "hidden.png",
            duration=1,
            frames_per_second=2,
            save_video=False,
        )
        with Image.open(output) as animation:
            animation.load()
            assert animation.size == (200, 200)
        assert not figure.get_visible()
        assert plt.gcf() is caller
        assert_allclose(caller_line.get_ydata(), [2, 3], atol=1e-12)
    finally:
        figure.clear()
        plt.close(caller)


def test_packaged_palette_returns_independent_data_and_rejects_paths() -> None:
    """Cache reuse cannot leak mutations or interpret names as paths.

    A cache retains data for reuse. Returning independent copies prevents one caller's in-place
    changes, or mutations, from altering cached data seen by another caller.
    """
    original = colormap_viridis()
    changed = colormap_viridis()
    changed[:] = 0
    assert_allclose(colormap_viridis(), original, atol=1e-12)
    with pytest.raises(ValueError, match="colormap"):
        colormap_viridis("../viridis")
