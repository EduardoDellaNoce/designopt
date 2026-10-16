"""Check figure formatting, legends, static export, and rotating 3-D animation export.

Exports write through staged files, so a failure keeps prior output bytes. Tests use a
noninteractive backend, read the written files back, and close every figure they create.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import rcParams
from matplotlib.animation import FFMpegWriter
from matplotlib.artist import Artist
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.testing import assert_allclose
from PIL import Image, ImageSequence

from designopt.core.plotting import (
    activate_graphics_object,
    format_figure_text,
    legend_valid,
    save_figure,
    save_gif_video_3d_azimuth_rotation,
    save_print_figure,
    set_figure_size,
    style_axes,
)


@pytest.fixture(autouse=True)
def _close_new_pyplot_figures() -> Iterator[None]:
    before = set(plt.get_fignums())
    yield
    for number in set(plt.get_fignums()) - before:
        plt.close(number)


@pytest.fixture
def figure() -> Iterator[Figure]:
    """Supply a figure with a noninteractive canvas and release its artists afterward."""
    owned = Figure()
    FigureCanvasAgg(owned)
    try:
        yield owned
    finally:
        owned.clear()


class _FailingArtist(Artist):
    """Raise a controlled rendering failure after figure formatting."""

    def draw(self, renderer: object) -> None:
        raise RuntimeError("fixture_render_failure")


def _decode_first_video_frame(path: Path) -> Image.Image:
    decoded = subprocess.run(
        [
            FFMpegWriter.bin_path(),
            "-v",
            "error",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
        timeout=30,
    )
    return Image.open(BytesIO(decoded.stdout))


def _is_nonblank(image: Image.Image) -> bool:
    return bool(np.any(np.ptp(np.asarray(image.convert("RGB")).reshape(-1, 3), axis=0) > 0))


def test_figure_activation_returns_the_supplied_axes(figure: Figure) -> None:
    axes = figure.subplots()
    assert activate_graphics_object(axes) is axes


def test_figure_activation_rejects_invalid_graphics_objects() -> None:
    with pytest.raises(TypeError, match="graphics_object"):
        activate_graphics_object(42)  # type: ignore[arg-type]


def test_legend_excludes_missing_and_removed_artists(figure: Figure) -> None:
    axes = figure.subplots()
    first = axes.plot([0, 1], [0, 1])[0]
    removed = axes.plot([0, 1], [1, 0])[0]
    second = axes.plot([0, 1], [2, 3])[0]
    removed.remove()
    accepted_labels = ("increasing sample", "shifted sample")
    rejected_labels = ("unavailable sample", "detached sample")
    legend = legend_valid(
        axes,
        (first, None, removed, second),
        (accepted_labels[0], rejected_labels[0], rejected_labels[1], accepted_labels[1]),
        loc="upper left",
    )
    assert legend is not None
    assert legend.get_visible()
    visible_labels = {text.get_text() for text in legend.get_texts()}
    assert set(accepted_labels).issubset(visible_labels)
    assert set(rejected_labels).isdisjoint(visible_labels)


def test_legend_without_valid_artists_is_not_created(figure: Figure) -> None:
    assert legend_valid(figure.subplots(), [None], ["unused"]) is None


def test_figure_text_formatting_applies_title_size_and_interpreter(figure: Figure) -> None:
    axes = figure.subplots()
    axes.plot([0, 1], [0, 1], label="series")
    axes.set_title("$title$")
    axes.legend()
    format_figure_text(
        figure,
        interpreter="none",
        text_font_size=8,
        axes_font_size=9,
        label_font_size=10,
        title_font_size=11,
        legend_font_size=12,
        use_minimum_font_size=False,
    )
    assert_allclose(axes.title.get_fontsize(), 11, rtol=1e-12)
    assert not axes.title.get_parse_math()


def test_figure_text_formatting_changes_only_the_selected_figure(figure: Figure) -> None:
    axes = figure.subplots()
    axes.set_xlabel("coordinate")
    other = Figure()
    other_axes = other.subplots()
    other_axes.set_xlabel("unrelated")
    unrelated_size = other_axes.xaxis.label.get_fontsize()
    before = dict(rcParams)
    try:
        assert format_figure_text(figure, label_font_size=19, use_minimum_font_size=False) is figure
        assert_allclose(axes.xaxis.label.get_fontsize(), 19, rtol=1e-12)
        assert_allclose(other_axes.xaxis.label.get_fontsize(), unrelated_size, rtol=1e-12)
        assert dict(rcParams) == before
    finally:
        rcParams.update(before)
        other.clear()


def test_axes_grid_disable_and_minimum_tick_sizes_are_honored(figure: Figure) -> None:
    """A minimum font size raises small text without removing ticks or shrinking larger labels."""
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


def test_figure_size_in_pixels_uses_the_figure_resolution(figure: Figure) -> None:
    assert set_figure_size(figure, [320, 240], units="pixels", position=[20, 30]) is figure
    assert_allclose(figure.get_size_inches() * figure.dpi, [320, 240])


def test_figure_size_in_centimeters_converts_to_inches(figure: Figure) -> None:
    """One inch is 2.54 centimeters."""
    assert set_figure_size(figure, [10, 5], units="centimeters") is figure
    assert_allclose(figure.get_size_inches(), np.array([10, 5]) / 2.54)


def test_print_export_creates_each_requested_format(figure: Figure, tmp_path: Path) -> None:
    figure.subplots().plot([0, 1], [0, 1])
    created = save_print_figure(
        figure, tmp_path / "print", print_format=("png", "pdf"), resolution=72
    )
    assert {path.suffix for path in created} == {".png", ".pdf"}
    assert all(path.is_file() for path in created)


def test_print_export_decodes_dotted_alias_and_nonalias_formats(
    figure: Figure, tmp_path: Path
) -> None:
    """Case and leading dots select the same image encoders for both format kinds."""
    figure.set_size_inches(1, 1)
    figure.set_dpi(40)
    figure.subplots().plot([0, 1], [0, 1])
    for spelling, expected_format in ((".PNG", "PNG"), (".jpeg", "JPEG")):
        outputs = save_print_figure(
            figure, tmp_path / spelling.lstrip("."), print_format=(spelling,)
        )
        for output in outputs:
            with Image.open(output) as image:
                image.load()
                assert image.format == expected_format
                assert _is_nonblank(image)


@pytest.mark.parametrize(
    ("options", "token"),
    [
        ({"print_format": ("pdf",), "page_layout": "bestfit"}, "page_layout"),
        ({"print_format": ("png",), "page_layout": "fillpage"}, "PDF"),
        ({"print_format": ("png",), "eps_level": 2}, "EPS"),
        ({"print_format": ("pdf",), "renderer": "painters"}, "renderer"),
        ({"print_format": ("pdf",), "content_type": "vector"}, "content_type"),
        ({"print_format": ("pdf",), "renderer": "painters", "content_type": "vector"}, "renderer"),
        ({"print_format": ("png",), "paper_position_mode": "auto"}, "paper_position_mode"),
        ({"print_format": ("eps",), "eps_level": 2}, "eps_level"),
        ({"print_format": ("eps",), "eps_preview": False}, "eps_preview"),
        ({"print_format": ("eps",), "eps_color_space": "cmyk"}, "eps_color_space"),
        ({"print_format": ("eps-b&w",)}, "eps-b&w"),
    ],
)
def test_unsupported_print_control_is_rejected_before_any_change(
    tmp_path: Path, options: dict[str, object], token: str
) -> None:
    """The figure keeps its size and blue face color, and no file is written."""
    figure = plt.figure(facecolor="blue")
    original_size = figure.get_size_inches().copy()
    with pytest.raises(ValueError, match=re.escape(token)):
        save_print_figure(figure, tmp_path / "unsupported", size=(1.0, 1.0), **options)
    assert_allclose(figure.get_size_inches(), original_size, atol=1e-12)
    assert_allclose(figure.get_facecolor(), [0.0, 0.0, 1.0, 1.0], atol=1e-12)
    assert not list(tmp_path.iterdir())


def test_numeric_background_channels_must_be_finite(figure: Figure, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="color"):
        save_print_figure(figure, tmp_path / "invalid", color=(0.0, np.nan, 1.0))


def test_supported_size_and_resolution_affect_written_geometry(
    figure: Figure, tmp_path: Path
) -> None:
    """Doubling the resolution doubles the raster pixels; doubling the size doubles the page."""
    save_print_figure(
        figure,
        tmp_path / "small",
        units="inches",
        size=(2.0, 1.0),
        print_format=("pdf", "png"),
        resolution=100,
    )
    save_print_figure(figure, tmp_path / "high-dpi", print_format=("png",), resolution=200)
    save_print_figure(
        figure, tmp_path / "large", units="inches", size=(4.0, 2.0), print_format=("pdf",)
    )
    with Image.open(tmp_path / "small.png") as raster:
        small_pixels = np.asarray(raster.size, dtype=float)
    with Image.open(tmp_path / "high-dpi.png") as raster:
        high_dpi_pixels = np.asarray(raster.size, dtype=float)
    assert_allclose(high_dpi_pixels, 2.0 * small_pixels, atol=2.0)
    page_sizes = []
    for filename in ("small.pdf", "large.pdf"):
        media_box = re.search(rb"/MediaBox\s*\[([^]]+)\]", (tmp_path / filename).read_bytes())
        assert media_box is not None
        coordinates = np.fromstring(media_box.group(1).decode("ascii"), sep=" ")
        page_sizes.append(coordinates[2:4] - coordinates[:2])
    assert np.all(page_sizes[1] > 1.8 * page_sizes[0])


def test_savefig_options_override_export_defaults(figure: Figure, tmp_path: Path) -> None:
    """A 2-inch figure at 60 dots per inch without tight bounds has 120 by 120 pixels."""
    figure.set_size_inches(2, 2)
    figure.subplots().plot([0, 1], [0, 1])
    save_figure(
        figure,
        tmp_path / "static",
        formats=["png"],
        savefig_options={"bbox_inches": None, "dpi": 60},
    )
    assert plt.imread(tmp_path / "static.png").shape[:2] == (120, 120)


def test_basic_render_failure_preserves_existing_destination(tmp_path: Path) -> None:
    figure = plt.figure()
    output = tmp_path / "plot.png"
    output.write_bytes(b"previous-completed-output")
    figure.add_artist(_FailingArtist())
    with pytest.raises(RuntimeError, match="fixture_render_failure"):
        save_figure(figure, output, formats=("png", "pdf"))
    assert output.read_bytes() == b"previous-completed-output"
    assert not output.with_suffix(".pdf").exists()


def test_print_render_failure_preserves_destination_and_figure(tmp_path: Path) -> None:
    figure = plt.figure(facecolor="blue")
    output = tmp_path / "plot.png"
    output.write_bytes(b"previous-completed-output")
    figure.add_artist(_FailingArtist())
    original_size = figure.get_size_inches().copy()
    with pytest.raises(RuntimeError, match="fixture_render_failure"):
        save_print_figure(figure, output, size=(2.0, 2.0), color="red")
    assert output.read_bytes() == b"previous-completed-output"
    assert_allclose(figure.get_size_inches(), original_size, atol=1e-12)
    assert_allclose(figure.get_facecolor(), [0.0, 0.0, 1.0, 1.0], atol=1e-12)


def test_invalid_second_print_destination_preserves_existing_output(tmp_path: Path) -> None:
    """A directory at the PDF path stops the export before the PNG bytes are replaced."""
    figure = plt.figure(facecolor="blue")
    output = tmp_path / "plot.png"
    output.write_bytes(b"previous-completed-output")
    output.with_suffix(".pdf").mkdir()
    with pytest.raises(ValueError, match="destinations"):
        save_print_figure(figure, output, print_format=("png", "pdf"), color="red", size=(1.0, 1.0))
    assert output.read_bytes() == b"previous-completed-output"
    assert_allclose(figure.get_facecolor(), [0.0, 0.0, 1.0, 1.0], atol=1e-12)


def test_rotation_gif_encodes_timing_and_restores_view(tmp_path: Path) -> None:
    """Two frames per second over one second give two frames of 500 milliseconds each."""
    figure = plt.figure()
    axes = figure.add_subplot(111, projection="3d")
    axes.plot([0, 1], [0, 1], [0, 1])
    original = (axes.elev, axes.azim)
    output = save_gif_video_3d_azimuth_rotation(
        figure,
        tmp_path / "rotation",
        axes=axes,
        initial_azimuth=45,
        elevation=30,
        duration=1,
        frames_per_second=2,
        save_video=False,
        gif_writer_options={"LoopCount": 0, "optimize": False},
    )
    assert isinstance(output, Path)
    assert output.is_file()
    with Image.open(output) as animation:
        assert animation.n_frames == 2
        assert animation.info["loop"] == 0
        frames = []
        for frame in ImageSequence.Iterator(animation):
            assert frame.info["duration"] == 500
            assert _is_nonblank(frame)
            frames.append(np.asarray(frame.convert("RGB")).copy())
        assert not np.array_equal(frames[0], frames[1])
    assert_allclose((axes.elev, axes.azim), original, rtol=1e-12, atol=1e-12)


def test_rotation_export_restores_rolled_camera_projection(figure: Figure, tmp_path: Path) -> None:
    figure.set_size_inches(2, 2)
    axis = figure.add_subplot(projection="3d")
    axis.plot([0, 1], [0, 1], [0, 1])
    axis.view_init(15, 25, roll=30, vertical_axis="x")
    projection = axis.get_proj().copy()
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
    """The controlled canvas fails if the exporter makes the hidden figure visible."""

    class HiddenCanvas(FigureCanvasAgg):
        def draw(self) -> None:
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
            figure, tmp_path / "hidden.png", duration=1, frames_per_second=2, save_video=False
        )
        with Image.open(output) as animation:
            animation.load()
            assert animation.size == (200, 200)
        assert not figure.get_visible()
        assert plt.gcf() is caller
        assert_allclose(caller_line.get_ydata(), [2, 3], atol=1e-12)
    finally:
        figure.clear()


def test_rotation_failure_preserves_output_and_restores_view(tmp_path: Path) -> None:
    figure = plt.figure()
    axes = figure.add_subplot(projection="3d")
    axes.view_init(elev=15.0, azim=25.0)
    figure.add_artist(_FailingArtist())
    output = tmp_path / "rotation.gif"
    output.write_bytes(b"previous-completed-animation")
    with pytest.raises(RuntimeError, match="fixture_render_failure"):
        save_gif_video_3d_azimuth_rotation(
            figure, output, axes=axes, duration=0.4, frames_per_second=5.0, save_video=False
        )
    assert output.read_bytes() == b"previous-completed-animation"
    assert axes.elev == pytest.approx(15.0)
    assert axes.azim == pytest.approx(25.0)


@pytest.mark.parametrize(
    ("options", "token"),
    [
        ({"save_gif": False, "save_video": False}, "at least one"),
        ({"duration": 0.1, "frames_per_second": 1}, "rounded frame count"),
        ({"gif_writer_options": ("Quality",)}, "name/value"),
    ],
)
def test_rotation_export_rejects_invalid_options(options: dict[str, object], token: str) -> None:
    figure = plt.figure()
    axes = figure.add_subplot(111, projection="3d")
    with pytest.raises(ValueError, match=token):
        save_gif_video_3d_azimuth_rotation(figure, "unused", axes=axes, **options)


def test_rotation_video_profile_writes_a_decodable_mpeg4_frame(tmp_path: Path) -> None:
    """FFmpeg decodes the first frame of the exported MPEG-4 video."""
    figure = plt.figure()
    axes = figure.add_subplot(111, projection="3d")
    axes.plot([0, 1], [0, 1], [0, 1])
    output = save_gif_video_3d_azimuth_rotation(
        figure,
        tmp_path / "rotation",
        axes=axes,
        duration=1,
        frames_per_second=1,
        save_gif=False,
        save_video=True,
        video_writer_profile="MPEG-4",
        video_writer_options={"bitrate": 200},
    )
    assert isinstance(output, Path)
    assert output.suffix == ".mp4"
    with _decode_first_video_frame(output) as frame:
        assert frame.width > 0 and frame.height > 0
        assert _is_nonblank(frame)


@pytest.mark.slow
def test_default_jpeg2000_video_decodes_and_restores_the_camera(
    figure: Figure, tmp_path: Path
) -> None:
    figure.set_size_inches(1, 1)
    figure.set_dpi(40)
    axes = figure.add_subplot(projection="3d")
    axes.plot([0, 1], [0, 1], [0, 1])
    original_view = (axes.elev, axes.azim, axes.roll)
    output = save_gif_video_3d_azimuth_rotation(
        figure,
        tmp_path / "default-profile",
        axes=axes,
        duration=1,
        frames_per_second=1,
        save_gif=False,
    )
    assert isinstance(output, Path)
    assert output.suffix == ".mj2"
    with _decode_first_video_frame(output) as image:
        image.load()
        assert image.width > 0 and image.height > 0
        assert _is_nonblank(image)
    assert_allclose((axes.elev, axes.azim, axes.roll), original_view, atol=1e-12)
