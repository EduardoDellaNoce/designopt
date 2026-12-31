# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check figure formatting, legends, static export, and rotating 3-D animation export.

Exports write through staged files, so a failure keeps the prior output bytes.
"""

from __future__ import annotations

import base64
import gc
import gzip
import locale
import pickle
import re
import subprocess
import warnings
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Literal, TypedDict

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import rc_context, rcParams
from matplotlib.animation import FFMpegWriter
from matplotlib.artist import Artist
from matplotlib.backend_bases import RendererBase
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, ScalarFormatter
from numpy.testing import assert_allclose
from PIL import Image, ImageSequence
from PIL.GifImagePlugin import GifImageFile

from designoptpy.core.plotting import (
    ExactDecimalFormatter,
    format_figure_text,
    legend_valid,
    load_figure,
    request_redraw,
    save_figure,
    save_gif_video_3d_azimuth_rotation,
    save_print_figure,
    set_figure_size,
    style_axes,
    use_exact_decimal_ticks,
)
from designoptpy.core.plotting.figures import DecadeLocator, ItemCount, set_omission_note
from designoptpy.core.plotting.style import figure_style, raster_dpi


@pytest.fixture
def figure() -> Iterator[Figure]:
    """Supply a figure on a noninteractive Agg canvas and clear it afterward."""
    owned = Figure()
    FigureCanvasAgg(owned)
    try:
        yield owned
    finally:
        owned.clear()


class _FailingArtist(Artist):
    """Raise a controlled rendering failure after figure formatting."""

    def draw(self, renderer: RendererBase) -> None:
        """Raise the controlled render failure."""
        raise RuntimeError("fixture_render_failure")


def _decode_first_video_frame(path: Path) -> Image.Image:
    """Decode the first frame of a video to a Pillow image with the configured FFmpeg."""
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
    )
    return Image.open(BytesIO(decoded.stdout))


def _is_nonblank(image: Image.Image) -> bool:
    """Return True if any RGB channel of the image varies across its pixels."""
    return bool(np.any(np.ptp(np.asarray(image.convert("RGB")).reshape(-1, 3), axis=0) > 0))


def _exact_labels(
    figure: Figure, ticks: list[float], limits: tuple[float, float], *, use_locale: bool = False
) -> list[str]:
    """Return the labels of ``ticks`` on an axis with ``limits`` and plain exact-decimal labels."""
    axis = figure.add_subplot()
    axis.set_xlim(*limits)
    axis.xaxis.set_major_locator(FixedLocator(ticks))
    formatter = ExactDecimalFormatter(useOffset=False, useMathText=False, useLocale=use_locale)
    axis.xaxis.set_major_formatter(formatter)
    return formatter.format_ticks(ticks)


@pytest.mark.parametrize(
    ("ticks", "limits", "expected"),
    [
        ([0.0, 0.5, 1.0, 1.5], (0.0, 1.5), ["0", "0.5", "1", "1.5"]),
        ([0.0, 5.0, 10.0], (0.0, 10.0), ["0", "5", "10"]),
        ([1.7, 1.75, 1.8], (1.7, 1.8), ["1.70", "1.75", "1.80"]),
        # ScalarFormatter alone writes "1" for 1.0001 on this range.
        ([1.0, 1.0001, 2.0], (0.0, 2.0), ["1", "1.0001", "2"]),
        # More than 20 decimals: each label gets its own significant digits, never "0.000...".
        ([0.0, 1e-25, 1.0], (0.0, 1.0), ["0", "1e\N{MINUS SIGN}25", "1"]),
    ],
)
def test_exact_decimal_formatter_writes_every_tick_exactly_with_one_decimal_count(
    figure: Figure, ticks: list[float], limits: tuple[float, float], expected: list[str]
) -> None:
    """An axis writes "0" and "1", not "0.0", never "1.8" beside "1.75", and never rounds a tick."""
    assert _exact_labels(figure, ticks, limits) == expected


@pytest.mark.parametrize(
    ("limits", "exponents"),
    [
        # Thirteen decades for at most ten ticks: step 2, anchored at 10^0, not at 10^-11.
        ((10.0**-11.5, 10.0**1.2), [-10, -8, -6, -4, -2, 0]),
        # Twenty-five decades: step 5 (never 3), at multiples of 5.
        ((1e-24, 1.0), [-20, -15, -10, -5, 0]),
    ],
)
def test_decade_ticks_use_a_round_exponent_step(
    limits: tuple[float, float], exponents: list[int]
) -> None:
    """A logarithmic axis labels decades at multiples of a 1, 2, or 5 exponent step."""
    ticks = DecadeLocator().tick_values(*limits)
    assert_allclose(ticks, [10.0**k for k in exponents])


def test_exact_decimal_ticks_keep_a_forced_numeric_offset(figure: Figure) -> None:
    """Replacing ScalarFormatter(useOffset=1000) keeps the "+1e3" offset of its labels."""
    axis = figure.add_subplot()
    axis.set_xlim(1000.0, 1001.0)
    axis.xaxis.set_major_locator(FixedLocator([1000.0, 1000.25, 1000.5]))
    axis.xaxis.set_major_formatter(ScalarFormatter(useOffset=1000.0, useMathText=False))
    use_exact_decimal_ticks(figure)
    formatter = axis.xaxis.get_major_formatter()
    assert isinstance(formatter, ExactDecimalFormatter)
    assert formatter.format_ticks([1000.0, 1000.25, 1000.5]) == ["0", "0.25", "0.50"]
    assert formatter.get_offset() == "+1e3"


def test_exact_decimal_formatter_keeps_the_locale_separators(figure: Figure) -> None:
    """A German locale keeps its group and decimal separators: "1.000,25", not "1,25"."""
    previous = locale.setlocale(locale.LC_NUMERIC)
    try:
        for name in ("de_DE.UTF-8", "de_DE", "German_Germany.1252"):
            try:
                locale.setlocale(locale.LC_NUMERIC, name)
                break
            except locale.Error:
                continue
        else:
            pytest.skip("No German locale (de_DE) is installed.")
        labels = _exact_labels(figure, [1000.0, 1000.25, 1000.5], (1000.0, 1000.5), use_locale=True)
    finally:
        locale.setlocale(locale.LC_NUMERIC, previous)
    assert labels == ["1.000", "1.000,25", "1.000,50"]


def test_redraw_request_returns_the_supplied_axes(figure: Figure) -> None:
    """A redraw request for axes returns the same axes object."""
    axes = figure.subplots()
    assert request_redraw(axes) is axes


def test_redraw_request_rejects_invalid_graphics_objects() -> None:
    """A redraw request for a value that is not a figure or axes raises TypeError."""
    with pytest.raises(TypeError, match="graphics_object"):
        request_redraw(42)  # type: ignore[arg-type]


def test_legend_excludes_missing_and_removed_artists(figure: Figure) -> None:
    """A legend excludes missing and detached artists and keeps the valid labels."""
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
    """A legend request without a valid artist returns None."""
    assert legend_valid(figure.subplots(), [None], ["unused"]) is None


def test_legend_valid_without_valid_entries_removes_the_old_legend(figure: Figure) -> None:
    """A legend request without valid entries removes the old legend of the axes."""
    axes = figure.subplots()
    line = axes.plot([0, 1], [0, 1])[0]
    assert legend_valid(axes, [line], ["sample"]) is not None
    line.remove()
    # The old legend draws its keys with its own artists, so it would still show the line.
    assert legend_valid(axes, [line], ["sample"]) is None
    assert axes.get_legend() is None


def test_figure_text_formatting_applies_title_size_and_interpreter(figure: Figure) -> None:
    """Panel titles on every side and figure titles, also of nested subfigures, get their sizes."""
    nested = figure.subfigures(1, 2, squeeze=False)[0, 1].subfigures(1, 1)
    nested.suptitle("nested")
    axes = figure.subfigs[0].subplots()
    axes.plot([0, 1], [0, 1], label="series")
    axes.set_title("$title$")
    axes.set_title("left", loc="left")
    figure.suptitle("figure")
    axes.legend()
    format_figure_text(
        figure,
        interpreter="none",
        text_font_size=8,
        axes_font_size=9,
        label_font_size=10,
        title_font_size=11,
        legend_font_size=12,
        figure_title_font_size=13,
        # Without the minimum-size policy, the exact sizes apply.
        use_minimum_font_size=False,
    )
    left_title = next(text for text in figure.findobj(match=Text) if text.get_text() == "left")
    suptitle = next(text for text in figure.findobj(match=Text) if text.get_text() == "figure")
    assert_allclose(float(axes.title.get_fontsize()), 11, rtol=1e-12)
    assert_allclose(float(left_title.get_fontsize()), 11, rtol=1e-12)
    assert_allclose(float(suptitle.get_fontsize()), 13, rtol=1e-12)
    nested_title = next(text for text in figure.findobj(match=Text) if text.get_text() == "nested")
    assert_allclose(float(nested_title.get_fontsize()), 13, rtol=1e-12)
    assert not axes.title.get_parse_math()


def test_latex_interpreter_switches_on_tex_typesetting(figure: Figure) -> None:
    """``"latex"`` switches on TeX typesetting, and the default ``"tex"`` switches it off."""
    axes = figure.subplots()
    axes.set_title("$x^2$")
    axes.set_xlabel("length")
    axes.plot([0, 1], [0, 1], label="sample")
    axes.legend()
    figure.suptitle("summary")
    # The figure is never drawn, so the test needs no LaTeX installation.
    format_figure_text(figure, interpreter="latex")
    texts = figure.findobj(match=Text)
    assert texts
    assert all(text.get_usetex() for text in texts)
    format_figure_text(figure)
    assert all(not text.get_usetex() and text.get_parse_math() for text in texts)


def test_figure_text_formatting_changes_only_the_selected_figure(figure: Figure) -> None:
    """Text formatting changes only the selected figure and leaves ``rcParams`` unchanged."""
    axes = figure.subplots()
    axes.set_xlabel("coordinate")
    other = Figure()
    other_axes = other.subplots()
    other_axes.set_xlabel("unrelated")
    unrelated_size = float(other_axes.xaxis.label.get_fontsize())
    before = dict(rcParams)
    try:
        assert format_figure_text(figure, label_font_size=19, use_minimum_font_size=False) is figure
        assert_allclose(float(axes.xaxis.label.get_fontsize()), 19, rtol=1e-12)
        assert_allclose(float(other_axes.xaxis.label.get_fontsize()), unrelated_size, rtol=1e-12)
        assert dict(rcParams) == before
    finally:
        rcParams.update(before)
        other.clear()


def test_axes_grid_disable_and_minimum_tick_sizes_are_honored(figure: Figure) -> None:
    """Grid removal and a minimum font size keep the tick positions and larger labels."""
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
        assert all(label.get_visible() and float(label.get_fontsize()) >= 20 for label in labels)


def test_figure_size_in_pixels_is_the_saved_image_size(figure: Figure, tmp_path: Path) -> None:
    """A size in pixels is the size of the default PNG when its shorter side is in range."""
    assert set_figure_size(figure, [1280, 800], units="pixels", position=[20, 30]) is figure
    save_figure(figure, tmp_path / "pixels", formats=("png",), pickle_file=False)
    with Image.open(tmp_path / "pixels.png") as image:
        assert image.size == (1280, 800)


def test_default_raster_resolution_keeps_the_shorter_side_in_range(
    figure: Figure, tmp_path: Path
) -> None:
    """The default PNG has a shorter side of 600 to 1000 pixels; an explicit DPI is exact."""
    for size in ((3.4, 2.1), (6.4, 3.955), (12.0, 12.0), (20.0, 1.0)):
        figure.set_size_inches(*size)
        save_figure(figure, tmp_path / "default", pickle_file=False)
        with Image.open(tmp_path / "default.png") as image:
            assert 600 <= min(image.size) <= 1000
    save_figure(figure, tmp_path / "exact", dpi=50, pickle_file=False)
    with Image.open(tmp_path / "exact.png") as image:
        assert image.size == (1000, 50)


@pytest.mark.parametrize(
    ("size", "layout"),
    [((3.4, 2.1), "constrained"), ((1.2, 0.8), "none")],
)
def test_cropped_default_resolution_keeps_the_shorter_side_in_range(
    size: tuple[float, float], layout: Literal["constrained", "none"], tmp_path: Path
) -> None:
    """A cropped labeled figure keeps 600 to 1000 pixels; raster_dpi rejects other domains."""
    with rc_context(figure_style()):
        # On the tiny canvas, the crop must include labels outside the original bounds.
        labeled = Figure(figsize=size)
        labeled.set_layout_engine(layout)
        axes = labeled.add_subplot()
        axes.set(title="title", xlabel="x label", ylabel="y label")
    save_figure(labeled, tmp_path / "cropped", crop=True, pickle_file=False)
    save_print_figure(labeled, tmp_path / "printed", crop=True, pickle_file=False)
    for name in ("cropped.png", "printed.png"):
        with Image.open(tmp_path / name) as image:
            assert 600 <= min(image.size) <= 1000, name
    # No whole DPI puts a 501-inch side in range, and 600 / 1e-310 overflows.
    for side in (501.0, 1e-310):
        with pytest.raises(ValueError, match="shorter side"):
            raster_dpi(side, side)


def test_default_resolution_corrects_its_measure_and_spares_vector_only_exports(
    tmp_path: Path,
) -> None:
    """Cropped saves reach the range after correction, with layout pads; tiny vector saves work."""
    with rc_context(figure_style()):
        tall = Figure(figsize=(1.19, 5.0), dpi=72, layout="constrained")
        square = Figure(figsize=(6.0, 6.0), layout="constrained")
        for labeled in (tall, square):
            labeled.add_subplot().set(title="Axis title", xlabel="coordinate", ylabel="response")
    save_figure(tall, tmp_path / "tall", crop=True, pickle_file=False)
    layout_pads = {"pad_inches": "layout"}
    save_figure(
        square, tmp_path / "square", crop=True, pickle_file=False, savefig_options=layout_pads
    )
    for name in ("tall.png", "square.png"):
        with Image.open(tmp_path / name) as image:
            assert 600 <= min(image.size) <= 1000, name
    tiny = Figure(figsize=(0.005, 0.005))
    save_figure(tiny, tmp_path / "tiny", formats=("svg",), pickle_file=False)
    save_print_figure(tiny, tmp_path / "printed", print_format=("svg",), pickle_file=False)
    save_print_figure(tiny, tmp_path / "editable", print_format=("pickle",))
    # A later candidate box outside the domain (a 2-point "i" cropped without padding) also
    # falls back, and the fallback is the figure DPI, not rcParams["savefig.dpi"].
    with rc_context({"savefig.pad_inches": 0.0, "savefig.dpi": 4000}):
        letter = Figure(figsize=(0.01, 0.03), dpi=72)
        letter.text(0.5, 0.5, "i", fontsize=2)
        save_figure(letter, tmp_path / "letter", formats=("svg",), crop=True, pickle_file=False)
        save_print_figure(letter, tmp_path / "letter", print_format=("svg",), crop=True)
        strip = Figure(figsize=(0.005, 1.0), dpi=1000)
        strip.add_artist(Rectangle((0, 0), 1, 1, transform=strip.transFigure, rasterized=True))
        save_figure(strip, tmp_path / "strip", formats=("svg",), pickle_file=False)
    encoded = re.search(r"base64,([^\"]+)", (tmp_path / "strip.svg").read_text())
    assert encoded is not None
    with Image.open(BytesIO(base64.b64decode(encoded.group(1)))) as embedded:
        assert embedded.size == (5, 1000)


def test_figure_size_in_centimeters_converts_to_inches(figure: Figure) -> None:
    """A size in centimeters converts at 2.54 centimeters per inch."""
    assert set_figure_size(figure, [10, 5], units="centimeters") is figure
    assert_allclose(figure.get_size_inches(), np.array([10, 5]) / 2.54)


def test_figure_size_in_points_converts_at_72_points_per_inch(figure: Figure) -> None:
    """A size in points converts at 72 points per inch."""
    assert set_figure_size(figure, [144, 72], units="pt") is figure
    assert_allclose(figure.get_size_inches(), [2.0, 1.0], rtol=1e-12)


def test_figure_size_none_keeps_the_current_size(figure: Figure) -> None:
    """``size=None`` keeps the current figure size."""
    figure.set_size_inches(3, 2)
    assert set_figure_size(figure) is figure
    # The Agg canvas has no window, so a position alone changes nothing visible.
    assert set_figure_size(figure, None, units="cm", position=[1, 1]) is figure
    assert_allclose(figure.get_size_inches(), [3.0, 2.0], rtol=1e-12)


@pytest.mark.parametrize("units", ["normalized", "characters", "furlongs"])
def test_screen_relative_figure_units_are_rejected(figure: Figure, units: str) -> None:
    """A screen-relative or unknown unit raises before any change, also without a size."""
    figure.set_size_inches(3, 2)
    with pytest.raises(ValueError, match="units"):
        set_figure_size(figure, [1, 1], units=units)
    with pytest.raises(ValueError, match="units"):
        set_figure_size(figure, units=units)
    assert_allclose(figure.get_size_inches(), [3.0, 2.0], rtol=1e-12)


def test_print_export_creates_each_requested_format(figure: Figure, tmp_path: Path) -> None:
    """Print export writes each requested format and, by default, the figure file."""
    figure.subplots().plot([0, 1], [0, 1])
    created = save_print_figure(
        figure, tmp_path / "print", print_format=("png", "pdf"), resolution=72
    )
    assert [path.name for path in created] == ["print.png", "print.pdf", "print.pickle.gz"]
    assert all(path.is_file() for path in created)


def test_print_export_decodes_dotted_alias_and_nonalias_formats(
    figure: Figure, tmp_path: Path
) -> None:
    """A format name in any case and with a leading dot selects the correct image encoder."""
    figure.set_size_inches(1, 1)
    figure.set_dpi(40)
    figure.subplots().plot([0, 1], [0, 1])
    for spelling, expected_format in ((".PNG", "PNG"), (".jpeg", "JPEG")):
        outputs = save_print_figure(
            figure, tmp_path / spelling.lstrip("."), print_format=(spelling,), pickle_file=False
        )
        for output in outputs:
            with Image.open(output) as image:
                image.load()
                assert image.format == expected_format
                assert _is_nonblank(image)


def test_unsupported_print_format_is_rejected_before_any_change(tmp_path: Path) -> None:
    """An unsupported print format raises before the figure changes or a file is written."""
    figure = plt.figure(facecolor="blue")
    original_size = figure.get_size_inches().copy()
    with pytest.raises(ValueError, match=re.escape("eps-b&w")):
        save_print_figure(
            figure, tmp_path / "unsupported", size=(1.0, 1.0), print_format=("eps-b&w",)
        )
    assert_allclose(figure.get_size_inches(), original_size, atol=1e-12)
    assert_allclose(np.asarray(figure.get_facecolor()), [0.0, 0.0, 1.0, 1.0], atol=1e-12)
    assert not list(tmp_path.iterdir())


def test_numeric_background_channels_must_be_finite(figure: Figure, tmp_path: Path) -> None:
    """A nonfinite background color channel raises ValueError."""
    with pytest.raises(ValueError, match="color"):
        save_print_figure(figure, tmp_path / "invalid", color=(0.0, np.nan, 1.0))


def test_supported_size_and_resolution_affect_written_geometry(
    figure: Figure, tmp_path: Path
) -> None:
    """Export size and resolution change the raster pixels and the page size independently."""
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
    """Explicit savefig options override the export defaults."""
    figure.set_size_inches(2, 2)
    figure.subplots().plot([0, 1], [0, 1])
    save_figure(
        figure,
        tmp_path / "static",
        formats=["png"],
        savefig_options={"bbox_inches": None, "dpi": 60},
    )
    # A 2-inch figure at 60 dots per inch without tight bounds has 120 by 120 pixels.
    assert plt.imread(tmp_path / "static.png").shape[:2] == (120, 120)


def test_repeated_formats_return_each_path_once(figure: Figure, tmp_path: Path) -> None:
    """A format named twice, also in another spelling, returns its path once."""
    created = save_figure(figure, tmp_path / "plot", formats=("png", ".PNG", "pdf", "png"))
    assert [path.name for path in created] == ["plot.png", "plot.pdf", "plot.pickle.gz"]


def _rgba_pixels(figure: Figure, dpi: float) -> np.ndarray:
    """Return the RGBA Agg pixels, shape ``(height, width, 4)``, of a figure."""
    stream = BytesIO()
    figure.savefig(stream, format="rgba", dpi=dpi)
    width, height = (figure.get_size_inches() * dpi).round().astype(int)
    return np.frombuffer(stream.getvalue(), dtype=np.uint8).reshape(height, width, 4)


def test_saved_figure_file_reloads_as_the_same_rotatable_figure(tmp_path: Path) -> None:
    """The figure file reloads as a pyplot figure with the same pixels and a rotatable view."""
    original = plt.figure(figsize=(2.0, 2.0))
    axes = original.add_subplot(projection="3d")
    axes.plot([0.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.5, 1.0])
    created = save_figure(original, tmp_path / "view", formats=("png",))
    assert [path.name for path in created] == ["view.png", "view.pickle.gz"]
    assert all(path.is_file() for path in created)
    reloaded = load_figure(tmp_path / "view.pickle.gz")
    assert plt.gcf() is reloaded
    np.testing.assert_array_equal(_rgba_pixels(reloaded, 40), _rgba_pixels(original, 40))
    (view,) = reloaded.axes
    view.view_init(elev=10.0, azim=75.0)  # type: ignore[attr-defined]
    assert (view.elev, view.azim) == (10.0, 75.0)  # type: ignore[attr-defined]
    assert not np.array_equal(_rgba_pixels(reloaded, 40), _rgba_pixels(original, 40))


def test_failed_figure_load_leaves_the_pyplot_figures_unchanged(tmp_path: Path) -> None:
    """A failed figure load keeps the open pyplot figures and the current figure."""
    stored = plt.figure(figsize=(1.0, 1.0))
    stored.add_subplot().plot([0.0, 1.0], [0.0, 1.0])
    # Both files fail after Matplotlib registers the unpickled figure: a record of another
    # Matplotlib version under an error filter, and a bare figure without the record.
    other_version = {"matplotlib_version": "0.0", "figure": stored}
    (tmp_path / "other-version.pickle.gz").write_bytes(gzip.compress(pickle.dumps(other_version)))
    (tmp_path / "bare.pickle.gz").write_bytes(gzip.compress(pickle.dumps(stored)))
    plt.close(stored)
    current = plt.figure()
    plt.figure()
    # The current figure is the older one, so closing only the newest figure is not enough.
    plt.figure(current)
    numbers = plt.get_fignums()
    with warnings.catch_warnings():  # restores the warning filters on exit
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning, match=r"saved with Matplotlib 0\.0"):
            load_figure(tmp_path / "other-version.pickle.gz")
    assert plt.get_fignums() == numbers
    assert plt.gcf() is current
    with pytest.raises(ValueError, match="does not hold a figure"):
        load_figure(tmp_path / "bare.pickle.gz")
    assert plt.get_fignums() == numbers
    assert plt.gcf() is current


def test_unpicklable_figure_still_saves_its_image_and_warns(tmp_path: Path) -> None:
    """A figure that cannot be pickled still saves its image and warns about the figure file."""
    figure = plt.figure(figsize=(1.0, 1.0))
    axis = figure.add_subplot()
    # Python pickles a function by its import name, and a lambda has none.
    axis.xaxis.set_major_formatter(lambda value, _: f"{value:g}")
    with pytest.warns(UserWarning, match=r"Figure file not written: lambda[.]pickle[.]gz"):
        created = save_figure(figure, tmp_path / "lambda")
    assert created == (tmp_path / "lambda.png",)
    assert (tmp_path / "lambda.png").is_file()
    assert not (tmp_path / "lambda.pickle.gz").exists()


def test_both_save_functions_share_the_default_resolution(figure: Figure, tmp_path: Path) -> None:
    """Both save functions save the whole canvas at the default resolution."""
    figure.set_size_inches(2.0, 1.0)
    figure.set_dpi(50)
    figure.subplots().plot([0, 1], [0, 1])
    save_figure(figure, tmp_path / "shared")
    save_print_figure(figure, tmp_path / "print")
    # Only a resolution of zero uses the figure DPI of 50.
    save_print_figure(figure, tmp_path / "figure-dpi", resolution=0)
    with Image.open(tmp_path / "shared.png") as image:
        assert image.size == (1200, 600)
    with Image.open(tmp_path / "print.png") as image:
        assert image.size == (1200, 600)
    with Image.open(tmp_path / "figure-dpi.png") as image:
        assert image.size == (100, 50)


def test_whole_canvas_saves_ignore_a_global_tight_bounding_box(
    figure: Figure, tmp_path: Path
) -> None:
    """A global ``savefig.bbox`` of ``"tight"`` does not crop whole-canvas saves."""
    figure.set_size_inches(2.0, 1.0)
    figure.subplots().plot([0, 1], [0, 1])
    # Matplotlib reads bbox_inches=None as this global setting. rc_context restores it.
    with rc_context({"savefig.bbox": "tight"}):
        save_figure(figure, tmp_path / "shared", dpi=200, pickle_file=False)
        save_print_figure(
            figure,
            tmp_path / "print",
            print_format=("png", "eps"),
            resolution=200,
            eps_bounding_box="loose",
            pickle_file=False,
        )
        save_figure(
            figure,
            tmp_path / "explicit",
            dpi=200,
            savefig_options={"bbox_inches": "tight"},
            pickle_file=False,
        )
    for name in ("shared.png", "print.png"):
        with Image.open(tmp_path / name) as image:
            assert image.size == (400, 200)
    bounding_box = re.search(
        rb"%%BoundingBox: (\d+) (\d+) (\d+) (\d+)", (tmp_path / "print.eps").read_bytes()
    )
    assert bounding_box is not None
    left, bottom, right, top = (int(value) for value in bounding_box.groups())
    # A loose bounding box of a 2 by 1 inch figure is 144 by 72 points.
    assert (right - left, top - bottom) == (144, 72)
    with Image.open(tmp_path / "explicit.png") as image:
        assert image.size != (400, 200)


def test_basic_render_failure_preserves_existing_destination(tmp_path: Path) -> None:
    """A render failure keeps the old destination bytes and writes no partial format."""
    figure = plt.figure()
    output = tmp_path / "plot.png"
    output.write_bytes(b"previous-completed-output")
    figure.add_artist(_FailingArtist())
    with pytest.raises(RuntimeError, match="fixture_render_failure"):
        save_figure(figure, output, formats=("png", "pdf"))
    assert output.read_bytes() == b"previous-completed-output"
    assert not output.with_suffix(".pdf").exists()


def test_print_render_failure_preserves_destination_and_figure(tmp_path: Path) -> None:
    """A print render failure keeps the old bytes and restores the figure size and color."""
    figure = plt.figure(facecolor="blue")
    output = tmp_path / "plot.png"
    output.write_bytes(b"previous-completed-output")
    figure.add_artist(_FailingArtist())
    original_size = figure.get_size_inches().copy()
    with pytest.raises(RuntimeError, match="fixture_render_failure"):
        save_print_figure(figure, output, size=(2.0, 2.0), color="red")
    assert output.read_bytes() == b"previous-completed-output"
    assert_allclose(figure.get_size_inches(), original_size, atol=1e-12)
    assert_allclose(np.asarray(figure.get_facecolor()), [0.0, 0.0, 1.0, 1.0], atol=1e-12)


def test_print_failure_restores_layout_engine_and_dependent_properties(
    figure: Figure, tmp_path: Path
) -> None:
    """A print failure restores the layout engine (also None), the DPI, and the size."""
    original_layout_engine = figure.get_layout_engine()
    original_size = figure.get_size_inches().copy()
    original_dpi = figure.dpi
    figure.add_artist(_FailingArtist())
    with pytest.raises(RuntimeError, match="fixture_render_failure"):
        save_print_figure(
            figure,
            tmp_path / "failed",
            size=(3.0, 2.0),
            figure_options={"dpi": 144, "layout_engine": "constrained"},
        )
    assert figure.get_layout_engine() is original_layout_engine
    assert figure.dpi == original_dpi
    assert_allclose(figure.get_size_inches(), original_size, atol=1e-12)


def test_invalid_second_print_destination_preserves_existing_output(tmp_path: Path) -> None:
    """An invalid later destination raises before an earlier output is replaced."""
    figure = plt.figure(facecolor="blue")
    output = tmp_path / "plot.png"
    output.write_bytes(b"previous-completed-output")
    output.with_suffix(".pdf").mkdir()
    with pytest.raises(ValueError, match="destinations"):
        save_print_figure(figure, output, print_format=("png", "pdf"), color="red", size=(1.0, 1.0))
    assert output.read_bytes() == b"previous-completed-output"
    assert_allclose(np.asarray(figure.get_facecolor()), [0.0, 0.0, 1.0, 1.0], atol=1e-12)


def test_rotation_gif_encodes_timing_and_restores_view(tmp_path: Path) -> None:
    """The rotation GIF keeps the frame timing and motion and restores the view."""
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
        gif_options={"loop": 0},
    )
    assert isinstance(output, Path)
    assert output.is_file()
    with Image.open(output) as animation:
        assert isinstance(animation, GifImageFile)
        # Two frames per second over one second give two frames of 500 ms.
        assert animation.n_frames == 2
        assert animation.info["loop"] == 0
        frames = []
        for frame in ImageSequence.Iterator(animation):
            assert frame.info["duration"] == 500
            assert _is_nonblank(frame)
            frames.append(np.asarray(frame.convert("RGB")).copy())
        assert not np.array_equal(frames[0], frames[1])
    assert_allclose((axes.elev, axes.azim), original, rtol=1e-12, atol=1e-12)


def test_rotation_gif_writes_every_view_even_when_views_repeat(
    figure: Figure, tmp_path: Path
) -> None:
    """The rotation GIF keeps one frame per view when all views are identical."""
    figure.set_size_inches(1, 1)
    axes = figure.add_subplot(projection="3d")
    # An empty 3-D axes without axis drawing looks the same from every azimuth.
    axes.set_axis_off()
    output = save_gif_video_3d_azimuth_rotation(
        figure, tmp_path / "blank", duration=1, frames_per_second=4, save_video=False
    )
    assert isinstance(output, Path)
    with Image.open(output) as animation:
        assert isinstance(animation, GifImageFile)
        assert animation.n_frames == 4
        delays = [frame.info["duration"] for frame in ImageSequence.Iterator(animation)]
    # A writer that merges identical frames would store one frame of 1000 ms.
    assert delays == [250, 250, 250, 250]


def test_rotation_gif_keeps_a_bounded_number_of_captured_frames(tmp_path: Path) -> None:
    """The rotation GIF writer holds a bounded number of captured frames in memory."""

    counts: list[int] = []

    def live_image_count() -> int:
        """Count the Pillow images that the garbage collector tracks."""
        return sum(isinstance(item, Image.Image) for item in gc.get_objects())

    class CountingCanvas(FigureCanvasAgg):
        """Render through Agg and record the live image count before each draw."""

        def draw(self) -> None:
            """Record the live image count, then draw the figure."""
            counts.append(live_image_count())
            super().draw()  # type: ignore[no-untyped-call]  # Agg omits the return annotation.

    figure = Figure(figsize=(1, 1))
    CountingCanvas(figure)
    axes = figure.add_subplot(projection="3d")
    axes.set_axis_off()
    axes.plot([0, 1], [0, 1], [0, 1])
    try:
        # Images that other code holds are in the baseline.
        baseline = live_image_count()
        output = save_gif_video_3d_azimuth_rotation(
            figure, tmp_path / "bounded", duration=1, frames_per_second=6, save_video=False
        )
        assert isinstance(output, Path)
        with Image.open(output) as animation:
            assert isinstance(animation, GifImageFile)
            assert animation.n_frames == 6
    finally:
        figure.clear()
    assert len(counts) == 6
    # A streamed writer holds at most the previous frame while it draws the next one.
    # A writer that keeps every frame has five live images before the last draw.
    assert max(counts) - baseline <= 3


def test_rotation_export_restores_rolled_camera_projection(figure: Figure, tmp_path: Path) -> None:
    """Rotation export restores the roll and the vertical axis of the camera."""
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
        gif_options={"duration": 1000},
    )
    # The projection matrix holds the full camera geometry, not only elevation and azimuth.
    assert_allclose(axis.get_proj(), projection, atol=1e-12)


def test_hidden_rotation_capture_preserves_borrowed_figure_selection(tmp_path: Path) -> None:
    """Hidden rotation capture keeps the figure hidden and the current figure of the caller."""

    class HiddenCanvas(FigureCanvasAgg):
        """Render through Agg and detect accidental activation of a hidden figure."""

        def draw(self) -> None:
            """Draw the figure and raise RuntimeError if capture made it visible."""
            if self.figure.get_visible():
                raise RuntimeError("visible capture")
            super().draw()  # type: ignore[no-untyped-call]  # Agg omits the return annotation.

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
        assert isinstance(output, Path)
        with Image.open(output) as animation:
            animation.load()
            assert animation.size == (200, 200)
        assert not figure.get_visible()
        assert plt.gcf() is caller
        assert_allclose(np.asarray(caller_line.get_ydata()), [2, 3], atol=1e-12)
    finally:
        figure.clear()


def test_rotation_failure_preserves_output_and_restores_view(tmp_path: Path) -> None:
    """A failed rotation export keeps the old bytes and restores the view."""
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


class _RotationOptions(TypedDict, total=False):
    """Rotation arguments whose values or combinations must fail validation."""

    save_gif: bool
    save_video: bool
    duration: float
    frames_per_second: float
    gif_options: tuple[str, ...] | dict[str, bool | float]
    camera_position: list[int]
    initial_azimuth: float


@pytest.mark.parametrize(
    ("options", "token"),
    [
        # The GIF and camera cases pass save_video=False, so they do not need FFmpeg.
        ({"save_gif": False, "save_video": False}, "at least one"),
        ({"duration": 0.1, "frames_per_second": 1}, "rounded frame count"),
        ({"gif_options": ("Quality",)}, "name/value"),
        ({"gif_options": {"optimize": True}, "save_video": False}, "unsupported gif_options"),
        # A GIF frame delay is at most 655350 ms.
        ({"gif_options": {"duration": 1e6}, "save_video": False}, "GIF delay"),
        (
            {"camera_position": [1, 1, 1], "initial_azimuth": 10.0, "save_video": False},
            "camera_position",
        ),
    ],
)
def test_rotation_export_rejects_invalid_options(
    options: _RotationOptions,
    token: str,
) -> None:
    """Invalid or ineffective rotation export options raise ValueError."""
    figure = plt.figure()
    axes = figure.add_subplot(111, projection="3d")
    with pytest.raises(ValueError, match=token):
        save_gif_video_3d_azimuth_rotation(figure, "unused", axes=axes, **options)


def test_rotation_video_profile_writes_a_decodable_mpeg4_frame(tmp_path: Path) -> None:
    """The MPEG-4 video profile writes a decodable nonblank frame."""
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
    """The default JPEG 2000 video (.mj2) decodes, and the export restores the camera."""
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


def test_omission_note_appears_only_with_an_omitted_item(figure: Figure) -> None:
    """A figure without omissions has no note; a nonzero omitted count is written."""
    assert set_omission_note(figure, [ItemCount.of("records", [False, False])]) is None
    label = set_omission_note(figure, [ItemCount.of("records", [True, False], shared=True)])
    assert label is not None and label.get_visible()
    assert label.get_text() == "records shown: 1; omitted from at least one panel as nonfinite: 1"


def test_omission_note_wraps_a_long_clause_inside_a_narrow_figure(figure: Figure) -> None:
    """A clause wider than the figure breaks between words, so its omitted count stays visible."""
    figure.set_size_inches(3.4, 3.0)
    figure.set_dpi(100.0)
    figure.set_layout_engine("constrained")
    figure.add_subplot().plot([0.0, 1.0], [0.0, 1.0])
    label = set_omission_note(
        figure, [ItemCount.of("records", [False] * 3, [True, False, False], shared=True)]
    )
    assert label is not None
    figure.draw_without_rendering()
    extent = label.get_window_extent()
    assert extent.x0 >= 0.0 and extent.x1 <= figure.bbox.width
    assert label.get_text().split()[-1] == "1"


def test_omission_note_of_an_animation_updates_one_label_with_stable_lines(figure: Figure) -> None:
    """Each frame rewrites the same footer label and keeps the line count of the largest note."""
    figure.set_size_inches(3.4, 3.0)
    bound = [ItemCount.of("records", [True] * 50, [False] * 50)]
    bound = [bound[0].largest(ItemCount.of("records", [False] * 50, [True] * 50))]
    first = set_omission_note(figure, [ItemCount.of("records", [False])], bound=bound)
    last = set_omission_note(figure, bound, bound=bound)
    assert first is last and last is not None
    assert len([text for text in figure.texts if text is last]) <= 1
    reserved = last.get_text().count("\n")
    assert reserved >= 1
    first = set_omission_note(figure, [ItemCount.of("records", [False])], bound=bound)
    assert first is not None and first.get_text().count("\n") == reserved
