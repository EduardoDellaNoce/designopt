"""Check integer widths, encoded workbook text, and portable figure export.

Manual decimal counts and channel fractions supply independent numeric references.
Small archive members control text encoding before the workbook reader loads cells.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.animation import FFMpegWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from designopt.core.io import (
    WorkbookReadLimits,
    get_number_digits_integer,
    preflight_workbook_worksheets,
    read_workbook_model_data,
)
from designopt.core.plotting import (
    colormap_cmocean,
    convert_base10hexcode_to_rgb,
    save_gif_video_3d_azimuth_rotation,
    save_print_figure,
)
from designopt.core.resources import ResourceBudgetPolicy


@pytest.fixture
def agg_figure() -> Iterator[Figure]:
    """Provide an invisible caller-owned figure and release it after each test."""
    figure = Figure(figsize=(1, 1), dpi=40)
    FigureCanvasAgg(figure)
    try:
        yield figure
    finally:
        figure.clear()
        plt.close(figure)


def test_digit_counts_preserve_decimal_boundaries_and_integer_minima() -> None:
    """Integer conversion must not round a value across a decimal power."""
    values = np.array(
        [[0, 9, -10], [999999999999999, 999999999999999999, -(2**63)]], dtype=np.int64
    )
    np.testing.assert_array_equal(get_number_digits_integer(values), [[1, 1, 2], [15, 18, 19]])
    np.testing.assert_array_equal(
        get_number_digits_integer(np.array([2**64 - 1], dtype=np.uint64)), [20]
    )


def test_digit_counts_truncate_fractions_and_preserve_unavailable_placeholders() -> None:
    """Fractions use their integer magnitude, and nonfinite inputs retain one digit."""
    values = [0.1, -0.01, 9.9, -10.5, np.nan, np.inf, -np.inf]
    np.testing.assert_array_equal(get_number_digits_integer(values), [1, 1, 1, 2, 1, 1, 1])


@pytest.mark.parametrize("width", [True, np.bool_(False), 1.5, 0, -1, "2"])
def test_packed_colors_reject_nonpositive_or_noninteger_widths(width: object) -> None:
    """Configuration errors must fail before plausible colors are produced."""
    with pytest.raises(ValueError, match="number_digits"):
        convert_base10hexcode_to_rgb(255, width)  # type: ignore[arg-type]


def test_packed_colors_preserve_channel_order_and_support_wide_channels() -> None:
    """The least significant channel is red, including widths beyond fixed integer storage."""
    np.testing.assert_allclose(
        convert_base10hexcode_to_rgb([[0x0000FF, 0x00FF00, 0xFF0000]]),
        [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]],
        atol=1e-12,
    )
    for width, expected in ((16, 255 / 18446744073709551615), (17, 255 / 295147905179352825855)):
        np.testing.assert_allclose(
            convert_base10hexcode_to_rgb(255, width), [expected, 0, 0], rtol=1e-12, atol=1e-30
        )
    np.testing.assert_allclose(convert_base10hexcode_to_rgb(2**63 - 1, 16), [0.5, 0, 0], atol=1e-12)
    np.testing.assert_allclose(
        convert_base10hexcode_to_rgb(255, 10**12), [0, 0, 0], atol=np.finfo(float).tiny
    )


@pytest.mark.parametrize("value", [-1, 1.5, True, 2**63, 1 + 1j])
def test_packed_colors_keep_raw_value_validation(value: object) -> None:
    """Wide channels must not bypass finite nonnegative packed-value validation."""
    with pytest.raises(ValueError, match="packed colors"):
        convert_base10hexcode_to_rgb(value, 16)


def _text_workbook(
    tmp_path: Path,
    encoding: str,
    runs: tuple[str, ...],
    *,
    phonetic: str = "",
    extra_entry: str = "",
) -> Path:
    """Write a tiny workbook with one encoded header and one numeric data row.

    Shared strings live in a separate archive member. Inline strings live inside one cell.
    Rich text stores several runs that OpenPyXL combines into one header value.
    """
    namespace = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    text = "".join(f"<r><t>{run}</t></r>" for run in runs)
    if phonetic:
        text += f'<rPh sb="0" eb="1"><t>{phonetic}</t></rPh>'
    shared_member = "xl/customStrings.xml"
    if encoding == "shared":
        cell = '<c r="A1" t="s"><v>0</v></c>'
        shared_override = (
            f'<Override PartName="/{shared_member}" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
        )
    else:
        cell = f'<c r="A1" t="inlineStr"><is>{text}</is></c>'
        shared_override = ""
    members = {
        "[Content_Types].xml": (
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" '
            'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            f"{shared_override}</Types>"
        ),
        "xl/workbook.xml": (
            f'<workbook xmlns="{namespace}" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="Inputs" sheetId="1" r:id="rId1"/></sheets></workbook>'
        ),
        "xl/_rels/workbook.xml.rels": (
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet1.xml" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"/>'
            "</Relationships>"
        ),
        "xl/worksheets/sheet1.xml": (
            f'<worksheet xmlns="{namespace}"><dimension ref="A1:B2"/><sheetData>'
            f'<row r="1">{cell}<c r="B1" t="inlineStr"><is><t>Measure</t></is></c></row>'
            '<row r="2"><c r="A2"><v>2</v></c><c r="B2"><v>5</v></c></row>'
            "</sheetData></worksheet>"
        ),
    }
    if encoding == "shared":
        extra_text = f"<si><t>{extra_entry}</t></si>" if extra_entry else ""
        members[shared_member] = f'<sst xmlns="{namespace}"><si>{text}</si>{extra_text}</sst>'
    path = tmp_path / "encoded.xlsx"
    with ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


@pytest.mark.parametrize("encoding", ["shared", "inline"])
@pytest.mark.parametrize("runs", [("x" * 64,), ("abcdef", "ghijkl")])
def test_workbook_preflight_rejects_oversized_resolved_text(
    tmp_path: Path, encoding: str, runs: tuple[str, ...]
) -> None:
    """A shared table or combined inline runs must fail the same eight-character limit."""
    path = _text_workbook(tmp_path, encoding, runs)
    limits = WorkbookReadLimits(maximum_cell_text_length=8)
    with pytest.raises(ValueError, match="maximum_cell_text_length"):
        preflight_workbook_worksheets(path, limits)
    with pytest.raises(ValueError, match="maximum_cell_text_length"):
        read_workbook_model_data(path, has_header=True, quantity_columns=[1], limits=limits)


@pytest.mark.parametrize("encoding", ["shared", "inline"])
def test_workbook_text_limit_resets_per_entry_and_excludes_phonetic_annotations(
    tmp_path: Path, encoding: str
) -> None:
    """At-limit rich headers remain readable despite separate text and pronunciation hints."""
    path = _text_workbook(
        tmp_path, encoding, ("1234", "5678"), phonetic="pronunciation", extra_entry="unused!"
    )
    result = read_workbook_model_data(
        path,
        has_header=True,
        quantity_columns=[1],
        limits=WorkbookReadLimits(maximum_cell_text_length=8),
    )
    np.testing.assert_allclose(result.design_samples, [[2]], atol=1e-12)
    np.testing.assert_allclose(result.measure_samples, [[5]], atol=1e-12)


def test_print_export_decodes_dotted_alias_and_nonalias_formats(
    agg_figure: Figure, tmp_path: Path
) -> None:
    """Case and leading dots select the same valid image encoders for both format kinds."""
    agg_figure.subplots().plot([0, 1], [0, 1])
    for spelling, expected_format in ((".PNG", "PNG"), (".jpeg", "JPEG")):
        outputs = save_print_figure(
            agg_figure, tmp_path / spelling.lstrip("."), print_format=(spelling,)
        )
        for output in outputs:
            with Image.open(output) as image:
                image.load()
                assert image.format == expected_format
                assert np.any(np.ptp(np.asarray(image.convert("RGB")).reshape(-1, 3), axis=0) > 0)


def test_cmocean_rejects_invalid_configuration_and_explicit_resource_limits() -> None:
    """The documented failures provide configuration tokens and scoped resource control."""
    with pytest.raises(TypeError, match="invert"):
        colormap_cmocean(invert=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="colormap"):
        colormap_cmocean("unknown-palette")
    with pytest.raises(OverflowError, match="maximum_samples"):
        colormap_cmocean(number_levels=3, resource_policy=ResourceBudgetPolicy(maximum_samples=2))


def test_cmocean_reports_the_missing_optional_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    """A controlled unavailable dependency produces the documented installation instruction."""
    monkeypatch.setitem(sys.modules, "cmocean.cm", None)
    with pytest.raises(ImportError, match="designopt-core\\[colors\\]"):
        colormap_cmocean()


@pytest.mark.slow
def test_default_jpeg2000_video_decodes_and_restores_the_camera(
    agg_figure: Figure, tmp_path: Path
) -> None:
    """The unchanged default codec and suffix must produce a nonblank decodable video."""
    axes = agg_figure.add_subplot(projection="3d")
    axes.plot([0, 1], [0, 1], [0, 1])
    original_view = (axes.elev, axes.azim, axes.roll)
    output = save_gif_video_3d_azimuth_rotation(
        agg_figure,
        tmp_path / "default-profile",
        axes=axes,
        duration=1,
        frames_per_second=1,
        save_gif=False,
    )
    assert isinstance(output, Path)
    assert output.suffix == ".mj2"
    decoded = subprocess.run(
        [
            FFMpegWriter.bin_path(),
            "-v",
            "error",
            "-i",
            str(output),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    with Image.open(BytesIO(decoded.stdout)) as image:
        image.load()
        assert image.width > 0 and image.height > 0
        assert np.any(np.ptp(np.asarray(image.convert("RGB")).reshape(-1, 3), axis=0) > 0)
    np.testing.assert_allclose((axes.elev, axes.azim, axes.roll), original_view, atol=1e-12)
