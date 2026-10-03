"""Check portable export controls and restoration after failure after rendering failures.

Caller-owned figures and existing destination files reveal property changes and replacement
failures.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.artist import Artist
from PIL import Image

from designopt.core.plotting.figures import (
    save_figure,
    save_gif_video_3d_azimuth_rotation,
    save_print_figure,
)


@pytest.mark.parametrize(
    ("name", "value", "format_name"),
    [
        ("renderer", "painters", "pdf"),
        ("content_type", "vector", "pdf"),
        ("page_layout", "bestfit", "pdf"),
        ("paper_position_mode", "auto", "png"),
        ("eps_level", 2, "eps"),
        ("eps_preview", False, "eps"),
        ("eps_color_space", "cmyk", "eps"),
    ],
)
def test_unsupported_control_is_rejected_before_mutation(
    tmp_path: Path, name: str, value: object, format_name: str
) -> None:
    """Reject a control that the implementation cannot implement before changing the figure."""
    figure = plt.figure(facecolor="blue")
    try:
        original_size = figure.get_size_inches().copy()
        with pytest.raises(ValueError, match=name):
            save_print_figure(
                figure,
                tmp_path / "unsupported",
                size=(1.0, 1.0),
                print_format=(format_name,),
                **{name: value},
            )
        np.testing.assert_allclose(figure.get_size_inches(), original_size, atol=1e-12)
        np.testing.assert_allclose(figure.get_facecolor(), [0.0, 0.0, 1.0, 1.0], atol=1e-12)
    finally:
        plt.close(figure)


class FailingArtist(Artist):
    """Raise a controlled rendering failure after figure formatting."""

    def draw(self, renderer: object) -> None:
        """Raise during rendering so the test can examine restoration after failure."""
        raise RuntimeError("fixture_render_failure")


def test_basic_render_failure_preserves_existing_destination(tmp_path: Path) -> None:
    """The basic exporter has the same prior-output guarantee as print export."""
    figure = plt.figure()
    output = tmp_path / "plot.png"
    output.write_bytes(b"previous-completed-output")
    try:
        figure.add_artist(FailingArtist())
        with pytest.raises(RuntimeError, match="fixture_render_failure"):
            save_figure(figure, output, formats=("png", "pdf"))
        assert output.read_bytes() == b"previous-completed-output"
        assert not output.with_suffix(".pdf").exists()
    finally:
        plt.close(figure)


def test_invalid_second_print_destination_preserves_existing_output(tmp_path: Path) -> None:
    """A directory at the Portable Document Format (PDF) path cannot replace prior Portable Network
    Graphics (PNG) bytes.
    """
    figure = plt.figure(facecolor="blue")
    output = tmp_path / "plot.png"
    output.write_bytes(b"previous-completed-output")
    output.with_suffix(".pdf").mkdir()
    try:
        with pytest.raises(ValueError, match="destinations"):
            save_print_figure(
                figure, output, print_format=("png", "pdf"), color="red", size=(1.0, 1.0)
            )
        assert output.read_bytes() == b"previous-completed-output"
        np.testing.assert_allclose(figure.get_facecolor(), [0.0, 0.0, 1.0, 1.0], atol=1e-12)
    finally:
        plt.close(figure)


def test_render_failure_preserves_destination_and_figure(tmp_path: Path) -> None:
    """A partial render cannot replace an existing completed output."""
    figure = plt.figure(facecolor="blue")
    output = tmp_path / "plot.png"
    output.write_bytes(b"previous-completed-output")
    try:
        figure.add_artist(FailingArtist())
        original_size = figure.get_size_inches().copy()
        with pytest.raises(RuntimeError, match="fixture_render_failure"):
            save_print_figure(figure, output, size=(2.0, 2.0), color="red")
        assert output.read_bytes() == b"previous-completed-output"
        np.testing.assert_allclose(figure.get_size_inches(), original_size, atol=1e-12)
        np.testing.assert_allclose(figure.get_facecolor(), [0.0, 0.0, 1.0, 1.0], atol=1e-12)
    finally:
        plt.close(figure)


def test_numeric_background_channels_must_be_finite(tmp_path: Path) -> None:
    """NaN red, green, and blue (RGB) values are rejected before formatting a caller-supplied
    figure.
    """
    figure = plt.figure()
    try:
        with pytest.raises(ValueError, match="color"):
            save_print_figure(figure, tmp_path / "invalid", color=(0.0, np.nan, 1.0))
    finally:
        plt.close(figure)


def test_rotation_failure_preserves_output_and_restores_view(tmp_path: Path) -> None:
    """An actual capture failure restores caller view and completed media."""
    figure = plt.figure()
    axes = figure.add_subplot(projection="3d")
    axes.view_init(elev=15.0, azim=25.0)
    figure.add_artist(FailingArtist())
    output = tmp_path / "rotation.gif"
    output.write_bytes(b"previous-completed-animation")
    try:
        with pytest.raises(RuntimeError, match="fixture_render_failure"):
            save_gif_video_3d_azimuth_rotation(
                figure, output, axes=axes, duration=0.4, frames_per_second=5.0, save_video=False
            )
        assert output.read_bytes() == b"previous-completed-animation"
        assert axes.elev == pytest.approx(15.0)
        assert axes.azim == pytest.approx(25.0)
    finally:
        plt.close(figure)


def test_supported_size_and_resolution_affect_written_geometry(tmp_path: Path) -> None:
    """Physical figure size changes Portable Document Format (PDF) pages and dots per inch (DPI)
    changes raster dimensions.
    """
    figure = plt.figure()
    try:
        save_print_figure(
            figure,
            tmp_path / "small",
            units="inches",
            size=(2.0, 1.0),
            print_format=("pdf", "png"),
            resolution=100,
        )
        save_print_figure(
            figure,
            tmp_path / "high-dpi",
            print_format=("png",),
            resolution=200,
        )
        save_print_figure(
            figure,
            tmp_path / "large",
            units="inches",
            size=(4.0, 2.0),
            print_format=("pdf",),
        )
        with Image.open(tmp_path / "small.png") as raster:
            small_pixels = np.asarray(raster.size, dtype=float)
        with Image.open(tmp_path / "high-dpi.png") as raster:
            high_dpi_pixels = np.asarray(raster.size, dtype=float)
        np.testing.assert_allclose(high_dpi_pixels, 2.0 * small_pixels, atol=2.0)
        page_sizes = []
        for filename in ("small.pdf", "large.pdf"):
            media_box = re.search(rb"/MediaBox\s*\[([^]]+)\]", (tmp_path / filename).read_bytes())
            assert media_box is not None
            coordinates = np.fromstring(media_box.group(1).decode("ascii"), sep=" ")
            page_sizes.append(coordinates[2:4] - coordinates[:2])
        assert np.all(page_sizes[1] > 1.8 * page_sizes[0])
    finally:
        plt.close(figure)
