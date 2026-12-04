# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check input limits, bounded ``.xlsx`` and ``.ods`` workbook reading, and model data."""

from __future__ import annotations

import warnings
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import openpyxl
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from opendocument_fixtures import (
    DEFAULT_MANIFEST,
    MEDIA_TYPE,
    NAMESPACES,
    content_text,
    manifest_text,
    write_opendocument,
)

from designoptpy.core import InputLimits
from designoptpy.core.io import (
    OpenDocumentCell,
    WorkbookModelData,
    iter_bounded_worksheet_rows,
    load_opendocument_workbook,
    preflight_opendocument_worksheets,
    preflight_workbook_worksheets,
    read_workbook_model_data,
    validate_workbook_archive,
)

_MAIN_NAMESPACE = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


type _CellValue = str | int | float | bool | None


def _write_workbook(path: Path, sheets: Sequence[Sequence[Sequence[_CellValue]]]) -> Path:
    """Save each row sequence as one worksheet, in order, and return ``path``."""
    workbook = openpyxl.Workbook()
    try:
        for index, rows in enumerate(sheets):
            worksheet = workbook.worksheets[0] if index == 0 else workbook.create_sheet()
            for row in rows:
                worksheet.append(tuple(row))
        workbook.save(path)
    finally:
        workbook.close()
    return path


def _design_measure_workbook(tmp_path: Path) -> Path:
    """Save ``samples.xlsx`` with sheet Inputs: header Design, Measure and data row 2, 5."""
    path = tmp_path / "samples.xlsx"
    workbook = openpyxl.Workbook()
    try:
        workbook.active.title = "Inputs"
        workbook.active.append(["Design", "Measure"])
        workbook.active.append([2.0, 5.0])
        workbook.save(path)
    finally:
        workbook.close()
    return path


def _rewrite_worksheet(path: Path, transform: Callable[[ET.Element], None]) -> None:
    """Rewrite ``xl/worksheets/sheet1.xml`` in place through ``transform``."""
    with ZipFile(path) as archive:
        members = [(member, archive.read(member.filename)) for member in archive.infolist()]
    with ZipFile(path, "w") as archive:
        for member, data in members:
            if member.filename == "xl/worksheets/sheet1.xml":
                root = ET.fromstring(data)
                transform(root)
                data = ET.tostring(root)
            archive.writestr(member, data)


def _text_workbook(
    tmp_path: Path,
    encoding: str,
    runs: tuple[str, ...],
    *,
    phonetic: str = "",
    extra_entry: str = "",
) -> Path:
    """Save ``encoded.xlsx`` with a rich-text header at A1 and the data row 2, 5.

    Parameters
    ----------
    encoding : str
        ``"shared"`` stores the A1 text in a shared-strings member; another value stores it inline.
    runs : tuple[str, ...]
        Text runs that form the A1 text.
    phonetic : str
        Pronunciation annotation of the A1 text; it does not count toward the text limit.
    extra_entry : str
        Separate shared-string entry with its own text limit.
    """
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
            f'<workbook xmlns="{_MAIN_NAMESPACE}" '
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
            f'<worksheet xmlns="{_MAIN_NAMESPACE}"><dimension ref="A1:B2"/><sheetData>'
            f'<row r="1">{cell}<c r="B1" t="inlineStr"><is><t>Measure</t></is></c></row>'
            '<row r="2"><c r="A2"><v>2</v></c><c r="B2"><v>5</v></c></row>'
            "</sheetData></worksheet>"
        ),
    }
    if encoding == "shared":
        extra_text = f"<si><t>{extra_entry}</t></si>" if extra_entry else ""
        members[shared_member] = f'<sst xmlns="{_MAIN_NAMESPACE}"><si>{text}</si>{extra_text}</sst>'
    path = tmp_path / "encoded.xlsx"
    with ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


class _ClosingWorkbook:
    """Expose controlled worksheets and record whether the reader closes the workbook."""

    def __init__(self, worksheets: Sequence[_RowsWorksheet]) -> None:
        """Store the worksheets and mark the workbook open."""
        self.worksheets = worksheets
        self.closed = False

    def close(self) -> None:
        """Mark the workbook closed."""
        self.closed = True


class _RowsWorksheet:
    """Yield controlled rows as values or as cell objects."""

    def __init__(self, rows: Sequence[Sequence[_CellValue]]) -> None:
        """Store the rows without normalizing them."""
        self._rows = rows

    def iter_rows(
        self, *, values_only: bool, **_: object
    ) -> Iterable[Sequence[_CellValue | SimpleNamespace]]:
        """Return the rows as values, or as cell-like objects with a ``value`` attribute."""
        if values_only:
            return iter(self._rows)
        return (tuple(SimpleNamespace(value=value) for value in row) for row in self._rows)


def _workbook_loader(workbook: _ClosingWorkbook) -> Callable[..., _ClosingWorkbook]:
    """Build a loader that ignores its options and returns ``workbook``."""

    def load_workbook(**_: object) -> _ClosingWorkbook:
        """Return the captured workbook without reading a file."""
        return workbook

    return load_workbook


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("maximum_rows", True, TypeError),
        ("maximum_cells", 0, ValueError),
        ("maximum_archive_compression_ratio", float("inf"), ValueError),
    ],
)
def test_input_limits_reject_boolean_nonpositive_and_infinite_values(
    field: str, value: bool | int | float, error: type[Exception]
) -> None:
    """Input limits reject Boolean, nonpositive, and infinite values and name the field."""
    with pytest.raises(error, match=field):
        replace(InputLimits(), **{field: value})


def test_input_limits_mapping_is_read_only() -> None:
    """The input-limit mapping shows the configured values and rejects assignment."""
    values = InputLimits(maximum_rows=12).as_mapping()
    assert values["maximum_rows"] == 12
    with pytest.raises(TypeError):
        values["maximum_rows"] = 1  # type: ignore[index]


def _two_member_archive(path: Path) -> None:
    """Write a ZIP archive with the two members first.xml and second.xml."""
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("first.xml", "x")
        archive.writestr("second.xml", "y")


def _duplicate_member_archive(path: Path) -> None:
    """Write a ZIP archive with two members named same.xml."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("same.xml", "x")
            archive.writestr("same.xml", "y")


def _compressible_archive(path: Path) -> None:
    """Write a ZIP archive with one highly compressible member of 20,000 bytes."""
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("large.xml", b"0" * 20_000)


@pytest.mark.parametrize(
    ("write_archive", "limits", "token"),
    [
        (_two_member_archive, InputLimits(maximum_archive_members=1), "archive members"),
        (_duplicate_member_archive, InputLimits(), "duplicate archive members"),
        (
            _compressible_archive,
            InputLimits(maximum_archive_compression_ratio=2.0),
            "compression ratio",
        ),
        (
            _compressible_archive,
            InputLimits(maximum_archive_expanded_bytes=10_000),
            "expanded bytes",
        ),
    ],
    ids=["member-count", "duplicate-member", "compression-ratio", "expanded-bytes"],
)
def test_workbook_archive_preflight_rejects_members_and_expansion(
    tmp_path: Path, write_archive: Callable[[Path], None], limits: InputLimits, token: str
) -> None:
    """Archive preflight rejects too many, duplicate, or over-expanding members."""
    path = tmp_path / "workbook.xlsx"
    write_archive(path)
    with pytest.raises(ValueError, match=token):
        validate_workbook_archive(path, limits)


@pytest.mark.parametrize("value", [np.array([[1 + 0j]]), np.array([[1 + 2j]], dtype=object)])
def test_model_data_rejects_complex_before_float_conversion(value: np.ndarray) -> None:
    """Model data rejects complex values, even with a zero imaginary part."""
    with pytest.raises(ValueError, match="real"):
        WorkbookModelData(value, [[2]], ("x",), ("y",))
    with pytest.raises(ValueError, match="real"):
        WorkbookModelData([[1]], value, ("x",), ("y",))


def test_model_data_preserves_nan_and_owns_equal_real_samples() -> None:
    """Model data keeps NaN samples, owns read-only arrays, and compares by content."""
    result = WorkbookModelData([[np.nan]], [[2]], ("x",), ("y",))
    assert np.isnan(result.design_samples[0, 0])
    assert not result.design_samples.flags.writeable
    assert WorkbookModelData([[1]], [[2]], ("x",), ("y",)) == WorkbookModelData(
        [[1]], [[2]], ("x",), ("y",)
    )


@pytest.mark.parametrize("dimension", [None, "A1:A1"])
def test_missing_or_understated_dimensions_preserve_numeric_content(
    tmp_path: Path, dimension: str | None
) -> None:
    """A missing or understated dimension declaration does not hide stored cells."""
    path = _design_measure_workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        """Remove the dimension declaration, or set it to the captured value."""
        node = root.find("{*}dimension")
        assert node is not None
        if dimension is None:
            root.remove(node)
        else:
            node.set("ref", dimension)

    _rewrite_worksheet(path, rewrite)
    info = preflight_workbook_worksheets(path, InputLimits())
    assert info[0].title == "Inputs"
    # The cell coordinates, not the dimension declaration, give the 2-by-2 extent.
    assert info[0].maximum_row == 2 and info[0].maximum_column == 2
    result = read_workbook_model_data(path, has_header=True, quantity_columns=[1])
    assert_allclose(result.design_samples, [[2]], atol=1e-12)
    assert_allclose(result.measure_samples, [[5]], atol=1e-12)


@pytest.mark.parametrize(
    ("coordinate", "token"), [("A999999", "maximum_rows"), ("ZZZZ1", "maximum_columns")]
)
def test_coordinate_preflight_rejects_sparse_extents_before_materialization(
    tmp_path: Path, coordinate: str, token: str
) -> None:
    """Sparse coordinates beyond the row or column limit fail before materialization."""
    path = _design_measure_workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        """Move the first cell to the captured coordinate."""
        cell = root.find(".//{*}c")
        assert cell is not None
        cell.set("r", coordinate)

    _rewrite_worksheet(path, rewrite)
    with pytest.raises(ValueError, match=token):
        preflight_workbook_worksheets(path, InputLimits(maximum_rows=3, maximum_columns=3))


def test_preflight_reports_uncached_formula_coordinates(tmp_path: Path) -> None:
    """Preflight reports all formula cells and, separately, those without a usable cache."""
    path = _design_measure_workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        """Add formulas at A2 and B2 and blank the cached value of A2."""
        cells = root.findall(".//{*}row")[-1].findall("{*}c")
        for cell in cells:
            ET.SubElement(cell, f"{{{_MAIN_NAMESPACE}}}f").text = "1+1"
        cells[0].find("{*}v").text = "  "

    _rewrite_worksheet(path, rewrite)
    info = preflight_workbook_worksheets(path, InputLimits())[0]
    assert info.uncached_formula_coordinates == frozenset({"A2"})
    assert info.formula_coordinates == frozenset({"A2", "B2"})


def test_preflight_reports_formula_locations_without_explicit_cell_references(
    tmp_path: Path,
) -> None:
    """Preflight infers formula locations when the cells have no reference attributes."""
    path = _design_measure_workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        """Remove the cell references and add an uncached formula at A2."""
        cells = root.findall(".//{*}row")[-1].findall("{*}c")
        for cell in cells:
            cell.attrib.pop("r")
        ET.SubElement(cells[0], f"{{{_MAIN_NAMESPACE}}}f").text = "1+1"
        cells[0].find("{*}v").text = None

    _rewrite_worksheet(path, rewrite)
    info = preflight_workbook_worksheets(path, InputLimits())[0]
    assert info.formula_coordinates == frozenset({"A2"})
    assert info.uncached_formula_coordinates == frozenset({"A2"})


@pytest.mark.parametrize("cached", ["NaN", "Infinity", "invalid"])
def test_preflight_rejects_unusable_numeric_formula_cache(tmp_path: Path, cached: str) -> None:
    """A NaN, infinite, or malformed formula cache fails with the cell location."""
    path = _design_measure_workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        """Add a formula at A2 with the captured cached text."""
        cell = root.findall(".//{*}row")[-1].findall("{*}c")[0]
        ET.SubElement(cell, f"{{{_MAIN_NAMESPACE}}}f").text = "1+1"
        cell.find("{*}v").text = cached

    _rewrite_worksheet(path, rewrite)
    with pytest.raises(ValueError, match="formula at A2"):
        preflight_workbook_worksheets(path, InputLimits())


def test_streamed_cells_reject_before_broad_row_retention() -> None:
    """The cell limit fails at the first excess row, before later rows are read."""

    class Sheet:
        """Expose two controlled rows and detect reading past the first excess cell budget."""

        def iter_rows(self, *, values_only: bool) -> Iterator[tuple[int, ...]]:
            """Yield (1, 2, 3) and (4, 5, 6), then raise AssertionError."""
            yield (1, 2, 3)
            yield (4, 5, 6)
            raise AssertionError("reader consumed rows past the first excess row")

    # Two rows of three cells exceed the limit of five cells at the second row.
    rows = iter(iter_bounded_worksheet_rows(Sheet(), limits=InputLimits(maximum_cells=5)))
    assert next(rows) == (1, 2, 3)
    with pytest.raises(ValueError, match="maximum_cells"):
        next(rows)


def test_styled_read_only_cells_survive_bounded_iterator(tmp_path: Path) -> None:
    """Bounded read-only iteration with ``values_only=False`` keeps the cell styles."""
    path = _design_measure_workbook(tmp_path)
    workbook = openpyxl.load_workbook(path)
    try:
        workbook.active["A2"].fill = openpyxl.styles.PatternFill(
            fill_type="solid", fgColor="FF12AB34"
        )
        workbook.save(path)
    finally:
        workbook.close()
    info = preflight_workbook_worksheets(path, InputLimits())[0]
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = tuple(
            iter_bounded_worksheet_rows(
                workbook.active, limits=InputLimits(), info=info, values_only=False
            )
        )
        assert rows[1][0].fill.fgColor.rgb == "FF12AB34"
        assert rows[1][0].value == 2
    finally:
        workbook.close()


@pytest.mark.parametrize("encoding", ["shared", "inline"])
@pytest.mark.parametrize("runs", [("x" * 64,), ("abcdef", "ghijkl")])
def test_workbook_preflight_rejects_oversized_resolved_text(
    tmp_path: Path, encoding: str, runs: tuple[str, ...]
) -> None:
    """Resolved rich text over the length limit fails for shared and inline strings."""
    path = _text_workbook(tmp_path, encoding, runs)
    limits = InputLimits(maximum_string_length=8)
    with pytest.raises(ValueError, match="maximum_string_length"):
        preflight_workbook_worksheets(path, limits)
    with pytest.raises(ValueError, match="maximum_string_length"):
        read_workbook_model_data(path, has_header=True, quantity_columns=[1], limits=limits)


@pytest.mark.parametrize("encoding", ["shared", "inline"])
def test_workbook_text_limit_resets_per_entry_and_excludes_phonetic_annotations(
    tmp_path: Path, encoding: str
) -> None:
    """The text limit applies per resolved entry and excludes phonetic annotations."""
    # The runs 1234 and 5678 form exactly eight characters, at the limit.
    path = _text_workbook(
        tmp_path, encoding, ("1234", "5678"), phonetic="pronunciation", extra_entry="unused!"
    )
    result = read_workbook_model_data(
        path, has_header=True, quantity_columns=[1], limits=InputLimits(maximum_string_length=8)
    )
    assert_allclose(result.design_samples, [[2]], atol=1e-12)
    assert_allclose(result.measure_samples, [[5]], atol=1e-12)


@pytest.mark.parametrize("quantity_columns", [(1,), 1], ids=["sequence", "scalar"])
def test_one_sheet_uses_zero_based_quantity_columns(
    tmp_path: Path, quantity_columns: int | tuple[int, ...]
) -> None:
    """One sheet splits at zero-based quantity columns and converts text and Booleans."""
    # Column 1 is the measure. Text "3" gives 3, "bad" gives NaN, and Booleans give 1 and 0.
    path = _write_workbook(
        tmp_path / "model.xlsx", [(("A", "B", "C"), (1, "3", True), (2, "bad", False))]
    )
    data = read_workbook_model_data(path, has_header=True, quantity_columns=quantity_columns)
    assert_allclose(data.design_samples, [[1.0, 1.0], [2.0, 0.0]])
    assert_allclose(data.measure_samples[0], [3.0])
    assert np.isnan(data.measure_samples[1, 0])
    assert data.design_variable_names == ("A", "C")
    assert data.measure_names == ("B",)


def test_two_sheets_are_design_then_measure(tmp_path: Path) -> None:
    """Two sheets give the design rows, then the paired measure rows, in sheet order."""
    path = _write_workbook(
        tmp_path / "model.xlsx", [(("x", "y"), (1, 2), (3, 4)), (("response",), (5,), (6,))]
    )
    data = read_workbook_model_data(path, has_header=True)
    assert_allclose(data.design_samples, [[1, 2], [3, 4]])
    assert_allclose(data.measure_samples, [[5], [6]])
    assert data.design_variable_names == ("x", "y")
    assert data.measure_names == ("response",)


def test_two_sheets_reject_quantity_columns(tmp_path: Path) -> None:
    """A two-sheet workbook rejects a measure-column selection that it cannot use."""
    path = _write_workbook(tmp_path / "model.xlsx", [((1, 2),), ((5,),)])
    with pytest.raises(ValueError, match="quantity_columns must be empty"):
        read_workbook_model_data(path, has_header=False, quantity_columns=(1,))


def test_quantity_columns_preserve_requested_order(tmp_path: Path) -> None:
    """Quantity columns give the measures in the requested order."""
    path = _write_workbook(tmp_path / "model.xlsx", [(("A", "B", "C"), (1, 2, 3), (4, 5, 6))])
    data = read_workbook_model_data(path, has_header=True, quantity_columns=(2, 0))
    assert_allclose(data.design_samples, [[2], [5]])
    assert_allclose(data.measure_samples, [[3, 1], [6, 4]])
    assert data.design_variable_names == ("B",)
    assert data.measure_names == ("C", "A")


def test_headerless_workbook_retains_first_numeric_row(tmp_path: Path) -> None:
    """Without a header, the first row is data and counts toward the row limit."""
    path = _write_workbook(tmp_path / "model.xlsx", [((1, 10), (2, 20))])
    result = read_workbook_model_data(path, has_header=False, quantity_columns=[1])
    assert_allclose(result.design_samples, [[1], [2]], rtol=1e-12)
    assert_allclose(result.measure_samples, [[10], [20]], rtol=1e-12)
    with pytest.raises(ValueError, match="rows"):
        read_workbook_model_data(path, has_header=False, limits=InputLimits(maximum_rows=1))


@pytest.mark.parametrize(
    ("sheets", "has_header", "quantity_columns", "expected"),
    [
        (
            # Unparseable text gives NaN, and "inf" gives infinity. Each nonfinite cell makes its
            # data row invalid and lists the row under its column.
            [(("A", "B", "C"), (1, "3", 10), (2, "bad", 20))],
            True,
            (2,),
            {
                "design": [[1.0, 3.0], [2.0, np.nan]],
                "measure": [[10.0], [20.0]],
                "invalid_design_rows": [1],
                "invalid_measure_rows": [],
                "complete_rows": [0],
                "design_by_column": [[], [1]],
                "measure_by_column": [[]],
            },
        ),
        (
            [(("Design", "Response"), (1, "1"), (2, "x"), (3, "3"))],
            True,
            (1,),
            {
                "design": [[1.0], [2.0], [3.0]],
                "measure": [[1.0], [np.nan], [3.0]],
                "invalid_design_rows": [],
                "invalid_measure_rows": [1],
                "complete_rows": [0, 2],
                "design_by_column": [[]],
                "measure_by_column": [[1]],
            },
        ),
        (
            [((1,), ("inf",)), ((5,), (6,))],
            False,
            (),
            {
                "design": [[1.0], [np.inf]],
                "measure": [[5.0], [6.0]],
                "invalid_design_rows": [1],
                "invalid_measure_rows": [],
                "complete_rows": [0],
                "design_by_column": [[1]],
                "measure_by_column": [[]],
            },
        ),
    ],
    ids=["unparseable-design-text", "unparseable-measure-text", "headerless-infinite-text"],
)
def test_workbook_import_reports_invalid_and_complete_data_rows(
    tmp_path: Path,
    sheets: Sequence[Sequence[Sequence[_CellValue]]],
    has_header: bool,
    quantity_columns: tuple[int, ...],
    expected: dict[str, list[list[float]] | list[int] | list[list[int]]],
) -> None:
    """The import reports invalid and complete rows as indices from the first data row."""
    path = _write_workbook(tmp_path / "model.xlsx", sheets)
    data = read_workbook_model_data(path, has_header=has_header, quantity_columns=quantity_columns)
    assert_array_equal(data.design_samples, expected["design"])
    assert_array_equal(data.measure_samples, expected["measure"])
    diagnostics = {
        "invalid_design_rows": data.invalid_design_rows,
        "invalid_measure_rows": data.invalid_measure_rows,
        "complete_rows": data.complete_rows,
    }
    for name, rows in diagnostics.items():
        assert rows.dtype == np.int64
        assert_array_equal(rows, np.asarray(expected[name], dtype=np.int64))
    for by_column, wanted in (
        (data.invalid_design_rows_by_column, expected["design_by_column"]),
        (data.invalid_measure_rows_by_column, expected["measure_by_column"]),
    ):
        assert len(by_column) == len(wanted)
        for rows, wanted_rows in zip(by_column, wanted, strict=True):
            assert rows.dtype == np.int64
            assert_array_equal(rows, np.asarray(wanted_rows, dtype=np.int64))


@pytest.mark.parametrize(
    ("sheets", "token"),
    [
        ([((1,),), ((2,),), ((3,),)], "sheets"),
        ([((1,), (2,)), ((10,),)], "row counts"),
    ],
    ids=["three-sheets", "unpaired-rows"],
)
def test_real_workbook_with_undefined_pairing_is_rejected(
    tmp_path: Path, sheets: list[tuple[tuple[int, ...], ...]], token: str
) -> None:
    """Three sheets, or two sheets with unequal row counts, fail instead of pairing rows."""
    path = _write_workbook(tmp_path / "model.xlsx", sheets)
    with pytest.raises(ValueError, match=token):
        read_workbook_model_data(path, has_header=False)


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (-1, ValueError),
        (1.5, TypeError),
        (np.nan, TypeError),
        (np.inf, TypeError),
        (1 + 1j, TypeError),
        ("1", TypeError),
        ((1, 1), ValueError),
    ],
)
def test_quantity_validation_precedes_workbook_access(
    tmp_path: Path, value: int | float | complex | str | tuple[int, ...], error: type[Exception]
) -> None:
    """Invalid quantity columns fail before the reader accesses the workbook."""
    # The absent file makes any workbook access fail with a different error.
    with pytest.raises(error, match="quantity_columns"):
        read_workbook_model_data(tmp_path / "absent.xlsx", has_header=True, quantity_columns=value)  # type: ignore[arg-type]


def test_out_of_range_quantity_column_is_rejected(tmp_path: Path) -> None:
    """A quantity column beyond the last column fails instead of dropping a measure."""
    path = _write_workbook(tmp_path / "model.xlsx", [(("A", "B"), (1, 2))])
    with pytest.raises(ValueError, match="quantity_columns"):
        read_workbook_model_data(path, has_header=True, quantity_columns=2)


def test_reader_closes_workbook_after_success(tmp_path: Path) -> None:
    """A successful read closes the workbook from the supplied loader."""
    workbook = _ClosingWorkbook([_RowsWorksheet((("x",), (2,)))])
    data = read_workbook_model_data(
        tmp_path / "model.xlsx", has_header=True, workbook_loader=_workbook_loader(workbook)
    )
    assert_allclose(data.design_samples, [[2]])
    assert workbook.closed


def test_supplied_loader_complex_cell_becomes_unavailable(tmp_path: Path) -> None:
    """A ``numpy.complex64`` cell becomes NaN, not its real part, without a warning."""
    # float() of a complex64 keeps only the real part and gives a ComplexWarning.
    workbook = _ClosingWorkbook([_RowsWorksheet((("x",), (np.complex64(1 + 2j),)))])
    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        data = read_workbook_model_data(
            tmp_path / "model.xlsx", has_header=True, workbook_loader=_workbook_loader(workbook)
        )
    assert np.isnan(data.design_samples[0, 0])


@pytest.mark.parametrize(
    ("worksheets", "options", "token"),
    [
        ([_RowsWorksheet((("A", "B"), (1, 2)))], {"quantity_columns": 2}, "quantity_columns"),
        ([_RowsWorksheet(()) for _ in range(3)], {}, "sheets"),
        ([_RowsWorksheet((("x",), (1,), (2,))), _RowsWorksheet((("y",), (3,)))], {}, "row counts"),
        (
            [_RowsWorksheet((("A",), (1,), (2,)))],
            {"limits": InputLimits(maximum_rows=2)},
            "maximum_rows",
        ),
        (
            [_RowsWorksheet((("A",), ("12345",)))],
            {"limits": InputLimits(maximum_string_length=4)},
            "maximum_string_length",
        ),
    ],
    ids=["column-range", "sheet-count", "row-pairing", "row-limit", "text-limit"],
)
def test_reader_closes_workbook_after_validation_failure(
    tmp_path: Path,
    worksheets: list[_RowsWorksheet],
    options: dict[str, int | InputLimits],
    token: str,
) -> None:
    """Each validation failure after loading still closes the workbook."""
    workbook = _ClosingWorkbook(worksheets)
    with pytest.raises(ValueError, match=token):
        read_workbook_model_data(
            tmp_path / "model.xlsx",
            has_header=True,
            workbook_loader=_workbook_loader(workbook),
            **options,
        )
    assert workbook.closed


def test_noncallable_loader_is_rejected_before_workbook_access(tmp_path: Path) -> None:
    """A noncallable workbook loader fails before the reader accesses the path."""
    with pytest.raises(TypeError, match="workbook_loader"):
        read_workbook_model_data(tmp_path / "absent.xlsx", has_header=True, workbook_loader=3)  # type: ignore[arg-type]


# --- OpenDocument spreadsheets (.ods) -------------------------------------------------------
#
# Each case holds the member texts of one archive. A cell expectation is ("empty",),
# ("number", value), ("text", value), ("bool", value), ("date-time",), or ("error", value),
# the cell kinds of the reference vector G332-opendocument-cells.json.

type _ExpectedCell = tuple[str] | tuple[str, object]

_STRING = 'office:value-type="string"'


def _text_cell(text: str, attributes: str = "") -> str:
    """Return a string cell element with one paragraph of ``text``."""
    return f"<table:table-cell {_STRING} {attributes}><text:p>{text}</text:p></table:table-cell>"


def _number_cell(value: str, attributes: str = "") -> str:
    """Return a float cell element with the decimal text ``value``."""
    return f'<table:table-cell office:value-type="float" office:value="{value}" {attributes}/>'


def _row(*cells: str, attributes: str = "") -> str:
    """Return a row element of the cells, without white space between them."""
    return f"<table:table-row {attributes}>{''.join(cells)}</table:table-row>"


def _sheet(name: str, *rows: str) -> str:
    """Return a ``table:table`` element with the sheet name and rows."""
    return f'<table:table table:name="{name}">{"".join(rows)}</table:table>'


_BLANK = "<table:table-cell/>"
_VALUES_CONTENT = content_text(
    _sheet(
        "Values",
        _row(_BLANK),
        _row(
            _BLANK,
            *(
                _text_cell(name)
                for name in ("name", "number", "check", "saved", "pending", "noted")
            ),
        ),
        _row(
            _BLANK,
            f'<table:table-cell {_STRING}><text:p>a<text:s text:c="3"/>b</text:p>'
            "<text:p>c</text:p></table:table-cell>",
            _number_cell("1.5"),
            f'<table:table-cell {_STRING} office:string-value="#DIV/0!" '
            'calcext:value-type="error"><text:p>#DIV/0!</text:p></table:table-cell>',
            '<table:table-cell table:formula="of:=1+1" office:value-type="float" '
            'office:value="2"/>',
            '<table:table-cell table:formula="of:=[.C3]*2"/>',
            '<table:table-cell office:value-type="float" office:value="7"><office:annotation>'
            "<text:p>note</text:p></office:annotation><text:p>7</text:p></table:table-cell>",
        ),
        _row(
            _BLANK,
            '<table:table-cell office:value-type="percentage" office:value="0.25"/>',
            '<table:table-cell office:value-type="currency" office:value="3.5"/>',
            _number_cell("100"),
            '<table:table-cell office:value-type="boolean" office:boolean-value="true"/>',
            '<table:table-cell office:value-type="date" office:date-value="2020-01-02"/>',
            '<table:table-cell office:value-type="time" office:time-value="PT01H02M03S"/>',
        ),
        _row(
            _BLANK,
            f"<table:table-cell {_STRING}/>",
            "<table:covered-table-cell/>",
            _number_cell("9"),
        ),
        _row(
            _BLANK,
            _number_cell("4", 'table:number-columns-repeated="2"'),
            attributes='table:number-rows-repeated="2"',
        ),
        _row('<table:table-cell table:style-name="ce1" table:number-columns-repeated="1000"/>'),
        _row(
            '<table:table-cell table:style-name="ce1"/>',
            attributes='table:number-rows-repeated="1000000"',
        ),
    )
)
_E: _ExpectedCell = ("empty",)
_VALUES_ROWS: tuple[tuple[_ExpectedCell, ...], ...] = (
    (_E,) * 7,
    (_E, *(("text", name) for name in ("name", "number", "check", "saved", "pending", "noted"))),
    (
        _E,
        ("text", "a   b\nc"),
        ("number", 1.5),
        ("error", "#DIV/0!"),
        ("number", 2.0),
        _E,
        ("number", 7.0),
    ),
    (
        _E,
        ("number", 0.25),
        ("number", 3.5),
        ("number", 100.0),
        ("bool", True),
        ("date-time",),
        ("date-time",),
    ),
    (_E, _E, _E, ("number", 9.0), _E, _E, _E),
    (_E, ("number", 4.0), ("number", 4.0), _E, _E, _E, _E),
    (_E, ("number", 4.0), ("number", 4.0), _E, _E, _E, _E),
)
_STYLES_XML = (
    '<?xml version="1.0" encoding="UTF-8"?><office:document-styles '
    f"{NAMESPACES}><office:styles>"
    '<style:style style:name="Bad" style:family="table-cell">'
    '<style:table-cell-properties fo:background-color="#EE6677"/></style:style>'
    "</office:styles></office:document-styles>"
)
_FILL_STYLES = (
    '<style:style style:name="ce1" style:family="table-cell">'
    '<style:table-cell-properties fo:background-color="#4477aa"/></style:style>'
    '<style:style style:name="ce2" style:family="table-cell" style:parent-style-name="Bad"/>'
    '<style:style style:name="ce3" style:family="table-cell">'
    '<style:table-cell-properties fo:background-color="transparent"/></style:style>'
    '<style:style style:name="ce4" style:family="table-cell" style:parent-style-name="ce5"/>'
    '<style:style style:name="ce5" style:family="table-cell" style:parent-style-name="ce4"/>'
    '<style:style style:name="ce6" style:family="table-cell" style:parent-style-name="Missing"/>'
)
_FILLS_CONTENT = content_text(
    _sheet(
        "Colors",
        _row(
            *(
                _text_cell(text, f'table:style-name="{style}"')
                for text, style in (
                    ("a", "ce1"),
                    ("b", "ce2"),
                    ("c", "ce3"),
                    ("d", "ce4"),
                    ("e", "ce6"),
                )
            ),
            '<table:table-cell table:style-name="ce2"/>',
        ),
        _row(
            '<table:table-cell table:number-columns-repeated="5"/>',
            _text_cell("f"),
            '<table:table-cell table:style-name="ce1"/>',
        ),
    ),
    automatic_styles=_FILL_STYLES,
)


@dataclass(frozen=True)
class _SheetCells:
    """Expected preflight record and parser grid of one OpenDocument sheet.

    Attributes
    ----------
    rows : tuple[tuple[_ExpectedCell, ...], ...]
        Parser grid from cell A1.
    fills : Mapping[str, str]
        ``#rrggbb`` fill of each filled cell, keyed by its A1 coordinate.
    """

    name: str
    maximum_row: int
    maximum_column: int
    formula_coordinates: tuple[str, ...]
    uncached_formula_coordinates: tuple[str, ...]
    error_coordinates: tuple[str, ...]
    rows: tuple[tuple[_ExpectedCell, ...], ...]
    fills: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _OpenDocumentCase:
    """One archive of the OpenDocument cell vector and its expected outcome.

    Attributes
    ----------
    styles_xml, manifest_xml : str | None
        Member texts, or ``None`` for no member.
    message : str | None
        Shared error message of a rejected case.
    parse_error : bool
        True when the parser, not the preflight, rejects the archive.
    """

    name: str
    content_xml: str
    styles_xml: str | None = None
    mimetype: str = MEDIA_TYPE
    manifest_xml: str | None = DEFAULT_MANIFEST
    fill_worksheets: tuple[str, ...] = ()
    sheets: tuple[_SheetCells, ...] = ()
    message: str | None = None
    parse_error: bool = False


_SIMPLE_CONTENT = content_text(_sheet("Data", _row(_number_cell("1"))))
_OPENDOCUMENT_CELL_CASES = (
    _OpenDocumentCase(
        # A blank first row and column, joined paragraphs, expanded spaces, an annotated number,
        # the error cell D3, and the formulas E3 and F3, of which F3 has no saved result. The
        # styled blank area after the values does not grow the 7-by-7 extent.
        "values",
        _VALUES_CONTENT,
        fill_worksheets=("Values",),
        sheets=(_SheetCells("Values", 7, 7, ("E3", "F3"), ("F3",), ("D3",), _VALUES_ROWS),),
    ),
    _OpenDocumentCase(
        # The sheets keep their document order.
        "two-sheets",
        content_text(
            _sheet("Zeta", _row(_number_cell("1"))) + _sheet("Alpha", _row(_number_cell("2")))
        ),
        sheets=(
            _SheetCells("Zeta", 1, 1, (), (), (), ((("number", 1.0),),)),
            _SheetCells("Alpha", 1, 1, (), (), (), ((("number", 2.0),),)),
        ),
    ),
    _OpenDocumentCase(
        # ce1 resolves directly, ce2 through its parent Bad of styles.xml, and the blank F1 lies
        # inside the extent. transparent, the cycle ce4/ce5, the missing parent of ce6, and the
        # styled blank G2 beyond the extent give no fill.
        "fills",
        _FILLS_CONTENT,
        styles_xml=_STYLES_XML,
        fill_worksheets=("Colors", "Absent"),
        sheets=(
            _SheetCells(
                "Colors",
                2,
                6,
                (),
                (),
                (),
                (
                    (("text", "a"), ("text", "b"), ("text", "c"), ("text", "d"), ("text", "e"), _E),
                    (_E, _E, _E, _E, _E, ("text", "f")),
                ),
                {"A1": "#4477aa", "B1": "#ee6677", "F1": "#ee6677"},
            ),
        ),
    ),
    _OpenDocumentCase(
        "template-mimetype",
        _SIMPLE_CONTENT,
        mimetype="application/vnd.oasis.opendocument.spreadsheet-template",
        message="an .ods workbook must declare the media type "
        "application/vnd.oasis.opendocument.spreadsheet in its mimetype member",
    ),
    _OpenDocumentCase(
        "missing-manifest",
        _SIMPLE_CONTENT,
        manifest_xml=None,
        message="the .ods workbook has no META-INF/manifest.xml member",
    ),
    _OpenDocumentCase(
        "encrypted",
        _SIMPLE_CONTENT,
        manifest_xml=manifest_text(encrypted=True),
        message="the .ods workbook is encrypted; save it without a password",
    ),
    _OpenDocumentCase("no-sheet", content_text(""), message="the .ods workbook has no sheet"),
    _OpenDocumentCase(
        "unnamed-sheet",
        content_text(f"<table:table>{_row(_number_cell('1'))}</table:table>"),
        message="the .ods workbook has a sheet without a name",
    ),
    _OpenDocumentCase(
        "duplicate-sheet",
        content_text(
            _sheet("Data", _row(_number_cell("1"))) + _sheet("Data", _row(_number_cell("2")))
        ),
        message="the .ods workbook has two sheets named 'Data'",
    ),
    _OpenDocumentCase(
        "nested-table",
        content_text(_sheet("Outer", _sheet("Inner", _row(_number_cell("1"))))),
        message="the .ods workbook has a table inside a table; "
        "the reader supports plain sheets only",
    ),
    _OpenDocumentCase(
        "invalid-repeat",
        content_text(_sheet("Data", _row(_number_cell("1", 'table:number-columns-repeated="0"')))),
        message="the .ods workbook has an invalid table:number-columns-repeated value '0'",
    ),
    _OpenDocumentCase(
        "grid-columns",
        content_text(
            _sheet("Wide", _row(_number_cell("1", 'table:number-columns-repeated="20000"')))
        ),
        message="the .ods sheet 'Wide' has a value beyond row 1,048,576 or column 16,384",
    ),
    _OpenDocumentCase(
        # White space between the cells of a row fails in the parser.
        "whitespace-in-row",
        content_text(_sheet("Data", f"<table:table-row> {_number_cell('1')}</table:table-row>")),
        parse_error=True,
    ),
)


def _cell_kind(cell: OpenDocumentCell) -> _ExpectedCell:
    """Return the reference-vector cell kind of one loaded cell."""
    if cell.data_type == "e":
        return ("error", cell.value)
    if cell.data_type == "d":
        return ("date-time",)
    if cell.value is None:
        return ("empty",)
    kinds = {"n": "number", "s": "text", "b": "bool"}
    return (kinds[cell.data_type], cell.value)


@pytest.mark.parametrize("case", _OPENDOCUMENT_CELL_CASES, ids=lambda case: case.name)
def test_opendocument_cells_follow_the_reference_vector(
    tmp_path: Path, case: _OpenDocumentCase
) -> None:
    """An ``.ods`` archive gives the reference values, records, and fills, or its shared error."""
    path = write_opendocument(
        tmp_path / "case.ods",
        case.content_xml,
        styles_xml=case.styles_xml,
        mimetype=case.mimetype,
        manifest_xml=case.manifest_xml,
    )
    if case.message is not None:
        with pytest.raises(ValueError) as raised:
            load_opendocument_workbook(path, InputLimits(), fill_worksheets=case.fill_worksheets)
        assert str(raised.value) == case.message
        return
    if case.parse_error:
        with pytest.raises(ValueError, match=r"^the \.ods workbook cannot be parsed: "):
            load_opendocument_workbook(path, InputLimits())
        return
    workbook = load_opendocument_workbook(path, InputLimits(), fill_worksheets=case.fill_worksheets)
    try:
        assert workbook.sheetnames == [sheet.name for sheet in case.sheets]
        for info, worksheet, expected in zip(
            workbook.worksheet_info, workbook.worksheets, case.sheets, strict=True
        ):
            assert info.title == worksheet.title == expected.name
            assert info.archive_member == "content.xml"
            assert (info.maximum_row, info.maximum_column) == (
                expected.maximum_row,
                expected.maximum_column,
            )
            assert info.formula_coordinates == frozenset(expected.formula_coordinates)
            assert info.uncached_formula_coordinates == frozenset(
                expected.uncached_formula_coordinates
            )
            assert info.error_coordinates == frozenset(expected.error_coordinates)
            rows = [
                cast(tuple[OpenDocumentCell, ...], row)
                for row in worksheet.iter_rows(values_only=False)
            ]
            assert [tuple(_cell_kind(cell) for cell in row) for row in rows] == list(expected.rows)
            fills = {
                cell.coordinate: cell.fill_color for row in rows for cell in row if cell.fill_color
            }
            assert fills == dict(expected.fills)
    finally:
        workbook.close()


def _ods_limit_case(tables: str) -> str:
    """Return the ``content.xml`` text of one preflight-limit archive."""
    return content_text(tables)


# Each archive below has a few hundred bytes but expands beyond its limits.
_SMALL_LIMITS = InputLimits(maximum_columns=8, maximum_cells=40, maximum_string_length=16)
_LONG_TEXT = "x" * 1_000


@pytest.mark.parametrize(
    ("content", "limits", "message"),
    [
        (
            _ods_limit_case(
                _sheet("Wide", _row(_number_cell("1", 'table:number-columns-repeated="9"')))
            ),
            _SMALL_LIMITS,
            "worksheet exceeds maximum_columns",
        ),
        (
            _ods_limit_case(
                _sheet(
                    "Tall",
                    _row(*[_number_cell("1")] * 6, attributes='table:number-rows-repeated="7"'),
                )
            ),
            _SMALL_LIMITS,
            "worksheet exceeds maximum_cells",
        ),
        (
            _ods_limit_case(
                "".join(
                    _sheet(
                        name,
                        # Each sheet has 30 cells; the two hold 60, and the parser builds both.
                        _row(*[_number_cell("1")] * 6, attributes='table:number-rows-repeated="5"'),
                    )
                    for name in ("First", "Second")
                )
            ),
            _SMALL_LIMITS,
            "workbook sheets exceed maximum_cells together",
        ),
        (
            _ods_limit_case(
                _sheet(
                    "Spaces",
                    _row(
                        f'<table:table-cell {_STRING}><text:p>a<text:s text:c="20"/></text:p>'
                        "</table:table-cell>"
                    ),
                )
            ),
            _SMALL_LIMITS,
            "workbook cell exceeds maximum_string_length",
        ),
        (
            _ods_limit_case(
                _sheet(
                    "Text",
                    _row(
                        _text_cell(_LONG_TEXT, 'table:number-columns-repeated="10"'),
                        attributes='table:number-rows-repeated="10"',
                    ),
                )
            ),
            # 1,000 characters repeated over 10 by 10 cells give 100,000 characters.
            InputLimits(maximum_string_length=1_000, maximum_archive_expanded_bytes=50_000),
            "workbook text exceeds maximum_archive_expanded_bytes",
        ),
        (
            _ods_limit_case(
                _sheet("Grid", _row(_number_cell("1", 'table:number-columns-repeated="20000"')))
            ),
            # The parser would truncate beyond column 16,384, so the grid rule raises here too.
            InputLimits(maximum_columns=20_000, maximum_cells=50_000),
            "the .ods sheet 'Grid' has a value beyond row 1,048,576 or column 16,384",
        ),
    ],
    ids=["columns", "cells", "sheets-together", "spaces", "total-text", "grid"],
)
def test_opendocument_preflight_bounds_repeats_and_text_before_parsing(
    tmp_path: Path, content: str, limits: InputLimits, message: str
) -> None:
    """The preflight rejects repeats and texts that expand beyond the limits, before parsing."""
    path = write_opendocument(tmp_path / "limits.ods", content)
    with pytest.raises(ValueError) as raised:
        # The preflight never parses, so each rejection precedes the parser.
        preflight_opendocument_worksheets(path, limits)
    assert str(raised.value) == message


_MODEL_DATA_CONTENT = content_text(
    _sheet(
        "Samples",
        _row(_text_cell("x1"), _text_cell("q"), _text_cell("x2")),
        _row(_number_cell("1"), _number_cell("10"), _number_cell("0.5")),
        _row(_number_cell("2"), _number_cell("20"), _text_cell("abc")),
        _row(_number_cell("3"), _BLANK, _number_cell("1.5")),
        _row(_number_cell("4"), _number_cell("40"), _number_cell("2.5")),
    )
)
# The same table as _MODEL_DATA_CONTENT, written with OpenPyXL.
_MODEL_DATA_ROWS: tuple[tuple[_CellValue, ...], ...] = (
    ("x1", "q", "x2"),
    (1, 10, 0.5),
    (2, 20, "abc"),
    (3, None, 1.5),
    (4, 40, 2.5),
)


def test_opendocument_model_workbook_reads_like_the_xlsx_reader(tmp_path: Path) -> None:
    """An ``.ods`` model workbook gives the same matrices and names as the same ``.xlsx`` table."""
    # The model-data case of G332-opendocument-readers.json.
    opendocument = read_workbook_model_data(
        write_opendocument(tmp_path / "model.ods", _MODEL_DATA_CONTENT),
        quantity_columns=(1,),
        has_header=True,
    )
    excel = read_workbook_model_data(
        _write_workbook(tmp_path / "model.xlsx", [_MODEL_DATA_ROWS]),
        quantity_columns=(1,),
        has_header=True,
    )
    assert_array_equal(
        opendocument.design_samples, [[1.0, 0.5], [2.0, np.nan], [3.0, 1.5], [4.0, 2.5]]
    )
    assert_array_equal(opendocument.measure_samples, [[10.0], [20.0], [np.nan], [40.0]])
    assert opendocument.design_variable_names == ("x1", "x2")
    assert opendocument.measure_names == ("q",)
    assert_array_equal(opendocument.design_samples, excel.design_samples)
    assert_array_equal(opendocument.measure_samples, excel.measure_samples)
    assert opendocument.design_variable_names == excel.design_variable_names
    assert opendocument.measure_names == excel.measure_names
