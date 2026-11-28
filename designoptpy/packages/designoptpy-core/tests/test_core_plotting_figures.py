# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check figure formatting, legends, static export, and rotating 3-D animation export.

Exports write through staged files, so a failure keeps prior output bytes. Tests use a
noninteractive backend, read the written files back, and close every figure they create.
"""

from __future__ import annotations

import gc
import gzip
import pickle
import re
import subprocess
import warnings
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import rc_context, rcParams
from matplotlib.animation import FFMpegWriter
from matplotlib.artist import Artist
from matplotlib.backend_bases import RendererBase
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text
from numpy.testing import assert_allclose
from PIL import Image, ImageSequence

from designoptpy.core.plotting import (
    activate_graphics_object,
    format_figure_text,
    legend_valid,
    load_figure,
    save_figure,
    save_gif_video_3d_azimuth_rotation,
    save_print_figure,
    set_figure_size,
    style_axes,
)


@pytest.fixture
def figure() -> Iterator[Figure]:
    """Supply a figure with a noninteractive canvas and clear its artists afterward.

    No input arguments.

    Yields
    ------
    Figure
        Figure backed by FigureCanvasAgg; cleanup runs after success or failure.

    Notes
    -----
    A directly constructed figure has no pyplot manager or displayed window.

    Regression: Graphics tests must render without displaying windows and clear their
    directly owned figure after success or failure.
    """
    owned = Figure()
    FigureCanvasAgg(owned)
    try:
        yield owned
    finally:
        owned.clear()


class _FailingArtist(Artist):
    """Raise a controlled rendering failure after figure formatting."""

    def draw(self, renderer: RendererBase) -> None:
        """Raise the controlled render failure when the figure draws this artist.

        Parameters
        ----------
        renderer : RendererBase
            Matplotlib renderer passed by the figure; deliberately unused.

        Returns
        -------
        None
            No value; always raises RuntimeError with the fixture_render_failure marker.

        Notes
        -----
        Failure during drawing exercises staged-output recovery after temporary formatting changes.
        """
        raise RuntimeError("fixture_render_failure")


def _decode_first_video_frame(path: Path) -> Image.Image:
    """Decode the first video frame with the configured FFmpeg executable.

    Parameters
    ----------
    path : Path
        Existing video file produced by the export test.

    Returns
    -------
    Image.Image
        Pillow image backed by the captured PNG bytes; the caller closes it.

    Notes
    -----
    Decoding checks usable video content instead of file existence alone. Missing or failing FFmpeg
    raises its process error; decoding has a thirty-second timeout.
    """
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
    """Detect spatial variation in an image's red, green, and blue channels.

    Parameters
    ----------
    image : Image.Image
        Nonempty Pillow image, converted to three eight-bit color channels for comparison.

    Returns
    -------
    bool
        True if at least one color channel has a nonzero pixel range; false for a uniform image.

    Notes
    -----
    A nonzero channel range distinguishes drawn content from a blank uniform background without
    depending on a particular palette.
    """
    return bool(np.any(np.ptp(np.asarray(image.convert("RGB")).reshape(-1, 3), axis=0) > 0))


def test_figure_activation_returns_the_supplied_axes(figure: Figure) -> None:
    """Check figure activation returns the supplied axes.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The returned object must retain caller identity rather than creating a replacement axes.

    Regression: Activating supplied axes must return the same axes object.
    """
    axes = figure.subplots()
    assert activate_graphics_object(axes) is axes


def test_figure_activation_rejects_invalid_graphics_objects() -> None:
    """Check figure activation rejects invalid graphics objects.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The integer 42 is neither a figure nor axes.

    Regression: Invalid graphics values must raise a named type error.
    """
    with pytest.raises(TypeError, match="graphics_object"):
        activate_graphics_object(42)  # type: ignore[arg-type]


def test_legend_excludes_missing_and_removed_artists(figure: Figure) -> None:
    """Check legend excludes missing and removed artists.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Only artists still attached to the supplied axes can contribute visible legend entries.

    Regression: Legends must exclude absent and detached artists while keeping valid labels.
    """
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
    """Check legend without valid artists is not created.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    No valid artist means no meaningful legend entry can be constructed.

    Regression: An all-invalid legend request must return None.
    """
    assert legend_valid(figure.subplots(), [None], ["unused"]) is None


def test_legend_valid_without_valid_entries_removes_the_old_legend(figure: Figure) -> None:
    """Check that a legend request without valid entries removes the old legend.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The first call builds a legend for the line. After the line is removed, no entry is
    valid, so the axes must have no legend: the old legend draws its keys with its own
    artists and would still show the removed line.

    Regression: A stale legend that keeps keys for removed artists.
    """
    axes = figure.subplots()
    line = axes.plot([0, 1], [0, 1])[0]
    assert legend_valid(axes, [line], ["sample"]) is not None
    line.remove()
    assert legend_valid(axes, [line], ["sample"]) is None
    assert axes.get_legend() is None


def test_figure_text_formatting_applies_title_size_and_interpreter(figure: Figure) -> None:
    """Check figure text formatting applies title size and interpreter.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Disabling the minimum-size policy permits the exact requested size of 11 points.

    Regression: Title formatting must apply the requested size and disable math parsing.
    """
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


def test_latex_interpreter_switches_on_tex_typesetting(figure: Figure) -> None:
    """Check that ``"latex"`` switches on TeX typesetting and the default switches it off.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    ``"latex"`` sets the TeX switch of every existing text object. The default ``"tex"`` sets
    it off again and keeps Matplotlib math text on. The test never draws the figure, so it
    needs no LaTeX installation, and it changes no ``rcParams``.

    Regression: ``"latex"`` and ``"tex"`` giving the same result (a value without effect), or a
    default that needs an external LaTeX installation.
    """
    axes = figure.subplots()
    axes.set_title("$x^2$")
    axes.set_xlabel("length")
    axes.plot([0, 1], [0, 1], label="sample")
    axes.legend()
    figure.suptitle("summary")
    format_figure_text(figure, interpreter="latex")
    texts = figure.findobj(match=Text)
    assert texts
    assert all(text.get_usetex() for text in texts)
    format_figure_text(figure)
    assert all(not text.get_usetex() and text.get_parse_math() for text in texts)


def test_figure_text_formatting_changes_only_the_selected_figure(figure: Figure) -> None:
    """Check figure text formatting changes only the selected figure.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The selected label becomes 19 points. Unrelated labels and Matplotlib configuration must retain
    their prior values.

    Regression: Figure formatting must not alter another figure or global rendering defaults.
    """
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
    """Check axes grid disable and minimum tick sizes are honored.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A minimum font size raises small text without removing ticks or shrinking larger labels.

    Regression: Grid removal and minimum font sizing must preserve tick positions and larger labels.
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


def test_figure_size_in_pixels_uses_the_figure_resolution(figure: Figure) -> None:
    """Check figure size in pixels uses the figure resolution.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Pixel dimensions equal inch dimensions multiplied by dots per inch. Position must not change
    that conversion.

    Regression: Pixel sizing must account for the figure resolution.
    """
    assert set_figure_size(figure, [320, 240], units="pixels", position=[20, 30]) is figure
    assert_allclose(figure.get_size_inches() * figure.dpi, [320, 240])


def test_figure_size_in_centimeters_converts_to_inches(figure: Figure) -> None:
    """Check figure size in centimeters converts to inches.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    One inch is 2.54 centimeters.

    Regression: Centimeter sizing must use the exact inch conversion.
    """
    assert set_figure_size(figure, [10, 5], units="centimeters") is figure
    assert_allclose(figure.get_size_inches(), np.array([10, 5]) / 2.54)


def test_figure_size_in_points_converts_at_72_points_per_inch(figure: Figure) -> None:
    """Check that a figure size in points converts at 72 points per inch.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A point is 1/72 inch, so 144 by 72 points is 2 by 1 inches. The same case is in the
    reference vector ``G197-figure-size-units.json`` (288 by 216 points at 100 DPI).

    Regression: Points rejected or converted with the pixel or centimeter factor.
    """
    assert set_figure_size(figure, [144, 72], units="pt") is figure
    assert_allclose(figure.get_size_inches(), [2.0, 1.0], rtol=1e-12)


def test_figure_size_none_keeps_the_current_size(figure: Figure) -> None:
    """Check that ``size=None`` keeps the current figure size.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The Agg canvas has no window, so a position alone changes nothing that the test can see.
    Both calls must return the same figure and keep its 3 by 2 inch size.

    Regression: A required size forced callers to restate the size to keep it or to move the
    window only.
    """
    figure.set_size_inches(3, 2)
    assert set_figure_size(figure) is figure
    assert set_figure_size(figure, None, units="cm", position=[1, 1]) is figure
    assert_allclose(figure.get_size_inches(), [3.0, 2.0], rtol=1e-12)


@pytest.mark.parametrize("units", ["normalized", "characters", "furlongs"])
def test_screen_relative_figure_units_are_rejected(figure: Figure, units: str) -> None:
    """Check that screen-relative and unknown figure-size units raise without a change.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.
    units : str
        Unsupported unit: relative to the screen, relative to the system font, or unknown.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The units are checked before any change, also when no size is given, so the 3 by 2 inch
    size stays.

    Regression: A misspelled or screen-relative unit passing silently.
    """
    figure.set_size_inches(3, 2)
    with pytest.raises(ValueError, match="units"):
        set_figure_size(figure, [1, 1], units=units)
    with pytest.raises(ValueError, match="units"):
        set_figure_size(figure, units=units)
    assert_allclose(figure.get_size_inches(), [3.0, 2.0], rtol=1e-12)


def test_print_export_creates_each_requested_format(figure: Figure, tmp_path: Path) -> None:
    """Check print export creates each requested format.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A successful PNG and PDF request returns both files and, by default, the editable
    figure file after them, and creates all three.

    Regression: Static export must write every requested output format.
    """
    figure.subplots().plot([0, 1], [0, 1])
    created = save_print_figure(
        figure, tmp_path / "print", print_format=("png", "pdf"), resolution=72
    )
    assert [path.name for path in created] == ["print.png", "print.pdf", "print.pickle.gz"]
    assert all(path.is_file() for path in created)


def test_print_export_decodes_dotted_alias_and_nonalias_formats(
    figure: Figure, tmp_path: Path
) -> None:
    """Check print export decodes dotted alias and nonalias formats.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Case and leading dots select the same image encoders for both format kinds.

    Regression: Format aliases must select the correct nonblank image encoder.
    """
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
    """Check unsupported print format is rejected before any change.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The figure keeps its size and blue face color, and no file is written.

    Regression: Unsupported formats must fail before changing the figure or writing output.
    """
    figure = plt.figure(facecolor="blue")
    original_size = figure.get_size_inches().copy()
    with pytest.raises(ValueError, match=re.escape("eps-b&w")):
        save_print_figure(
            figure, tmp_path / "unsupported", size=(1.0, 1.0), print_format=("eps-b&w",)
        )
    assert_allclose(figure.get_size_inches(), original_size, atol=1e-12)
    assert_allclose(figure.get_facecolor(), [0.0, 0.0, 1.0, 1.0], atol=1e-12)
    assert not list(tmp_path.iterdir())


def test_numeric_background_channels_must_be_finite(figure: Figure, tmp_path: Path) -> None:
    """Check numeric background channels must be finite.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A color channel of NaN cannot define a valid finite background color.

    Regression: Nonfinite background channels must fail validation before rendering.
    """
    with pytest.raises(ValueError, match="color"):
        save_print_figure(figure, tmp_path / "invalid", color=(0.0, np.nan, 1.0))


def test_supported_size_and_resolution_affect_written_geometry(
    figure: Figure, tmp_path: Path
) -> None:
    """Check supported size and resolution affect written geometry.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Doubling the resolution doubles the raster pixels; doubling the size doubles the page.

    Regression: Export size and resolution must affect raster and page geometry independently.
    """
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
    """Check savefig options override export defaults.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A 2-inch figure at 60 dots per inch without tight bounds has 120 by 120 pixels.

    Regression: Explicit savefig options must override export geometry defaults.
    """
    figure.set_size_inches(2, 2)
    figure.subplots().plot([0, 1], [0, 1])
    save_figure(
        figure,
        tmp_path / "static",
        formats=["png"],
        savefig_options={"bbox_inches": None, "dpi": 60},
    )
    assert plt.imread(tmp_path / "static.png").shape[:2] == (120, 120)


def _rgba_pixels(figure: Figure, dpi: float) -> np.ndarray:
    """Return the Agg pixels of a figure.

    Parameters
    ----------
    figure : Figure
        Figure to render.
    dpi : float
        Positive resolution in dots per inch.

    Returns
    -------
    numpy.ndarray
        RGBA pixels, shape (height, width, 4), of the whole figure.
    """
    stream = BytesIO()
    figure.savefig(stream, format="rgba", dpi=dpi)
    width, height = (figure.get_size_inches() * dpi).round().astype(int)
    return np.frombuffer(stream.getvalue(), dtype=np.uint8).reshape(height, width, 4)


def test_saved_figure_file_reloads_as_the_same_rotatable_figure(tmp_path: Path) -> None:
    """Check that the editable figure file reopens as a figure with the same pixels.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The shared save function writes the image and ``<name>.pickle.gz``. The loader returns
    a figure registered with pyplot whose Agg render equals the render of the original, and
    whose three-dimensional axes accept a new view angle.

    Regression: A save path that drops the figure file, or a loader that returns a figure
    that draws differently, cannot be rotated, or is not shown by ``plt.show()``.
    """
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
    """Check that a load that fails keeps the open figures and the current figure.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for the figure files.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Matplotlib registers a pickled pyplot figure while it unpickles it. Two files fail after
    that step: a record with another Matplotlib version while a warning filter turns the
    version warning into an error, and a bare figure without the record. The current figure
    is the older of two open figures, so a load that only closes the new figure would leave
    the newer one current.

    Regression: A failed load that leaves an extra figure open or changes the current figure.
    """
    stored = plt.figure(figsize=(1.0, 1.0))
    stored.add_subplot().plot([0.0, 1.0], [0.0, 1.0])
    other_version = {"matplotlib_version": "0.0", "figure": stored}
    (tmp_path / "other-version.pickle.gz").write_bytes(gzip.compress(pickle.dumps(other_version)))
    (tmp_path / "bare.pickle.gz").write_bytes(gzip.compress(pickle.dumps(stored)))
    plt.close(stored)
    current = plt.figure()
    plt.figure()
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
    """Check that a figure with a lambda formatter saves its image with a warning.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Python pickles a function by its import name; a lambda has none, so the figure file
    cannot be written. The warning names that file, and the PNG is still written.

    Regression: An unpicklable figure must not lose its image or fail silently.
    """
    figure = plt.figure(figsize=(1.0, 1.0))
    axis = figure.add_subplot()
    axis.xaxis.set_major_formatter(lambda value, _: f"{value:g}")
    with pytest.warns(UserWarning, match=r"Figure file not written: lambda[.]pickle[.]gz"):
        created = save_figure(figure, tmp_path / "lambda")
    assert created == (tmp_path / "lambda.png",)
    assert (tmp_path / "lambda.png").is_file()
    assert not (tmp_path / "lambda.pickle.gz").exists()


def test_default_raster_saves_have_200_pixels_per_inch(figure: Figure, tmp_path: Path) -> None:
    """Check the default resolution of both save functions.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.
    tmp_path : Path
        Pytest-owned temporary directory for generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Both functions save the whole canvas by default, so a 2 by 1 inch figure at 200 dots per
    inch is 400 by 200 pixels, whatever the figure DPI (here 50), and keeps its 2:1 shape.
    The print function uses the figure DPI (50, so 100 by 50 pixels) only for a resolution
    of zero.

    Regression: A raster default that follows the 100-DPI figure default gives images below
    the intended resolution, or a default crop that changes the shape of the saved image.
    """
    figure.set_size_inches(2.0, 1.0)
    figure.set_dpi(50)
    figure.subplots().plot([0, 1], [0, 1])
    save_figure(figure, tmp_path / "shared")
    save_print_figure(figure, tmp_path / "print")
    save_print_figure(figure, tmp_path / "figure-dpi", resolution=0)
    with Image.open(tmp_path / "shared.png") as image:
        assert image.size == (400, 200)
    with Image.open(tmp_path / "print.png") as image:
        assert image.size == (400, 200)
    with Image.open(tmp_path / "figure-dpi.png") as image:
        assert image.size == (100, 50)


def test_whole_canvas_saves_ignore_a_global_tight_bounding_box(
    figure: Figure, tmp_path: Path
) -> None:
    """Check that a global ``savefig.bbox`` of ``"tight"`` does not crop whole-canvas saves.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.
    tmp_path : Path
        Pytest-owned temporary directory for generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Matplotlib reads ``bbox_inches=None`` as the global setting. Under
    ``rc_context({"savefig.bbox": "tight"})``, which restores the setting on exit, a 2 by 1
    inch figure must still give 400 by 200 pixels at 200 dots per inch from both save
    functions, and an EPS file with ``eps_bounding_box="loose"`` the bounding box 144 by 72
    points. An explicit ``bbox_inches`` of the caller still crops.

    Regression: whole-canvas exports that inherit a global tight crop and lose the shape of
    the figure.
    """
    figure.set_size_inches(2.0, 1.0)
    figure.subplots().plot([0, 1], [0, 1])
    with rc_context({"savefig.bbox": "tight"}):
        save_figure(figure, tmp_path / "shared", pickle_file=False)
        save_print_figure(
            figure,
            tmp_path / "print",
            print_format=("png", "eps"),
            eps_bounding_box="loose",
            pickle_file=False,
        )
        save_figure(
            figure,
            tmp_path / "explicit",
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
    assert (right - left, top - bottom) == (144, 72)
    with Image.open(tmp_path / "explicit.png") as image:
        assert image.size != (400, 200)


def test_basic_render_failure_preserves_existing_destination(tmp_path: Path) -> None:
    """Check basic render failure preserves existing destination.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The injected artist raises during drawing, before any destination replacement is committed.

    Regression: Failed rendering must keep old bytes and avoid partial new formats.
    """
    figure = plt.figure()
    output = tmp_path / "plot.png"
    output.write_bytes(b"previous-completed-output")
    figure.add_artist(_FailingArtist())
    with pytest.raises(RuntimeError, match="fixture_render_failure"):
        save_figure(figure, output, formats=("png", "pdf"))
    assert output.read_bytes() == b"previous-completed-output"
    assert not output.with_suffix(".pdf").exists()


def test_print_render_failure_preserves_destination_and_figure(tmp_path: Path) -> None:
    """Check print render failure preserves destination and figure.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Failure after temporary size and color changes must recover the original blue figure and
    completed file.

    Regression: A print render failure must restore figure formatting and preserve output bytes.
    """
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


def test_print_failure_restores_layout_engine_and_dependent_properties(
    figure: Figure, tmp_path: Path
) -> None:
    """Check print recovery restores layout aliases, resolution, and physical size.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture cleared after the test.
    tmp_path : Path
        Pytest-owned directory for temporary export files.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Regression: Restoring a layout flag must recover the original engine, including None.
    Recovery must retain physical dimensions when the requested properties also change DPI.
    """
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
    """Check invalid second print destination preserves existing output.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A directory at the PDF path stops the export before the PNG bytes are replaced.

    Regression: An invalid later destination must not replace an earlier completed output.
    """
    figure = plt.figure(facecolor="blue")
    output = tmp_path / "plot.png"
    output.write_bytes(b"previous-completed-output")
    output.with_suffix(".pdf").mkdir()
    with pytest.raises(ValueError, match="destinations"):
        save_print_figure(figure, output, print_format=("png", "pdf"), color="red", size=(1.0, 1.0))
    assert output.read_bytes() == b"previous-completed-output"
    assert_allclose(figure.get_facecolor(), [0.0, 0.0, 1.0, 1.0], atol=1e-12)


def test_rotation_gif_encodes_timing_and_restores_view(tmp_path: Path) -> None:
    """Check rotation GIF encodes timing and restores view.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Two frames per second over one second give two frames of 500 milliseconds each.

    Regression: GIF frames must retain timing, motion, and camera restoration.
    """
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
    """Check that the rotation GIF keeps one frame per view when all views are identical.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.
    tmp_path : Path
        Pytest-owned temporary directory for generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A 3-D axes without artists and with its axis drawing switched off looks the same from
    every azimuth. One second at four frames per second asks for four frames of 250 ms each.
    A writer that merges identical frames would store one frame of 1000 ms.

    Regression: Identical views merged into fewer frames, so the frame count and timing no
    longer match the request.
    """
    figure.set_size_inches(1, 1)
    axes = figure.add_subplot(projection="3d")
    axes.set_axis_off()
    output = save_gif_video_3d_azimuth_rotation(
        figure, tmp_path / "blank", duration=1, frames_per_second=4, save_video=False
    )
    assert isinstance(output, Path)
    with Image.open(output) as animation:
        assert animation.n_frames == 4
        delays = [frame.info["duration"] for frame in ImageSequence.Iterator(animation)]
    assert delays == [250, 250, 250, 250]


def test_rotation_gif_keeps_a_bounded_number_of_captured_frames(tmp_path: Path) -> None:
    """Check that the rotation GIF writer holds a bounded number of captured images.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The canvas counts the live Pillow images before it draws each frame. The count just
    before the export is the baseline, so images that other code holds do not matter. A
    streamed writer holds at most the previous frame while it draws the next one. The former
    writer kept every earlier frame, so its count rose by 11 over 12 frames.

    Regression: The GIF writer keeping all captured frames in memory, which forced a
    frame-count ceiling.
    """

    counts: list[int] = []

    def live_image_count() -> int:
        """Count the Pillow images that the garbage collector tracks.

        No input arguments.

        Returns
        -------
        int
            Number of live ``PIL.Image.Image`` objects.
        """
        return sum(isinstance(item, Image.Image) for item in gc.get_objects())

    class CountingCanvas(FigureCanvasAgg):
        """Render through Agg and record the live image count before each draw."""

        def draw(self) -> None:
            """Record the live image count, then draw the figure.

            No input arguments.

            Returns
            -------
            None
                No value.
            """
            counts.append(live_image_count())
            super().draw()

    figure = Figure(figsize=(1, 1))
    CountingCanvas(figure)
    axes = figure.add_subplot(projection="3d")
    axes.plot([0, 1], [0, 1], [0, 1])
    try:
        baseline = live_image_count()
        output = save_gif_video_3d_azimuth_rotation(
            figure, tmp_path / "bounded", duration=1, frames_per_second=12, save_video=False
        )
        assert isinstance(output, Path)
        with Image.open(output) as animation:
            assert animation.n_frames == 12
    finally:
        figure.clear()
    assert len(counts) == 12
    assert max(counts) - baseline <= 3


def test_rotation_export_restores_rolled_camera_projection(figure: Figure, tmp_path: Path) -> None:
    """Check rotation export restores rolled camera projection.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Matching projection matrices capture the full camera geometry, beyond elevation and azimuth
    alone.

    Regression: Rotation export must restore roll and the selected vertical camera axis.
    """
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
    assert_allclose(axis.get_proj(), projection, atol=1e-12)


def test_hidden_rotation_capture_preserves_borrowed_figure_selection(tmp_path: Path) -> None:
    """Check hidden rotation capture preserves borrowed figure selection.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The controlled canvas fails if the exporter makes the hidden figure visible.

    Regression: Hidden rotation capture must preserve visibility and the caller's selected figure.
    """

    class HiddenCanvas(FigureCanvasAgg):
        """Render through Agg while detecting accidental activation of a hidden figure."""

        def draw(self) -> None:
            """Draw a hidden figure and fail if capture makes it visible.

            No input arguments.

            Returns
            -------
            None
                No value. Raises RuntimeError if the figure is visible before drawing.

            Notes
            -----
            The visibility check makes unwanted hidden-figure activation observable during frame
            capture.
            """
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
    """Check rotation failure preserves output and restores view.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The failing artist triggers cleanup after temporary view changes, so the original 15-degree
    elevation and 25-degree azimuth must return.

    Regression: Failed rotation export must preserve bytes and restore the camera.
    """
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
        ({"gif_options": ("Quality",)}, "name/value"),
        ({"gif_options": {"optimize": True}, "save_video": False}, "unsupported gif_options"),
        ({"gif_options": {"duration": 1e6}, "save_video": False}, "GIF delay"),
        (
            {"camera_position": [1, 1, 1], "initial_azimuth": 10.0, "save_video": False},
            "camera_position",
        ),
    ],
)
def test_rotation_export_rejects_invalid_options(
    options: dict[str, bool | float | tuple[str, ...] | dict[str, bool | float] | list[int]],
    token: str,
) -> None:
    """Check rotation export rejects invalid options.

    Parameters
    ----------
    options : dict
        Parameterized option mapping or control value for the stated validation case.
    token : str
        Expected regular-expression fragment in the parameter's error message.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Cases disable both formats, round the frame count to zero, provide an incomplete name/value
    option sequence, pass a GIF option of a whole-animation writer, ask for a delay above the
    655350 ms limit of a GIF frame, or combine ``camera_position`` with an angle that would have
    no effect. The GIF and camera cases pass ``save_video=False``, so they do not depend on an
    FFmpeg installation.

    Regression: Invalid animation controls must fail rather than produce empty or disabled
    exports, and an option without effect must not pass silently.
    """
    figure = plt.figure()
    axes = figure.add_subplot(111, projection="3d")
    with pytest.raises(ValueError, match=token):
        save_gif_video_3d_azimuth_rotation(figure, "unused", axes=axes, **options)


def test_rotation_video_profile_writes_a_decodable_mpeg4_frame(tmp_path: Path) -> None:
    """Check rotation video profile writes a decodable MPEG-4 frame.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    FFmpeg decodes the first frame of the exported MPEG-4 video.

    Regression: The MPEG-4 profile must create a decodable nonblank MP4 frame.
    """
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
    """Check default JPEG 2000 video decodes and restores the camera.

    Parameters
    ----------
    figure : Figure
        Noninteractive figure fixture whose artists are cleared after the test.
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The default suffix is .mj2. A decoded nonblank frame verifies usable output rather than only
    file existence.

    Regression: Default video export must decode JPEG 2000 and restore its camera.
    """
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
