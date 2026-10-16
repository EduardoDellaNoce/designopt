"""Check input limits, bounded Excel Open XML (XLSX) workbook reading, and model data records.

A workbook is a ZIP archive of Extensible Markup Language (XML) members. The reader checks
the archive and the worksheet XML against ``InputLimits`` before it loads cells. Tiny real
workbooks and rewritten XML members supply the controlled inputs.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import warnings
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import openpyxl
import pytest
from numpy.testing import assert_allclose

from designopt.core import InputLimits
from designopt.core.io import (
    WorkbookModelData,
    iter_bounded_worksheet_rows,
    preflight_workbook_worksheets,
    read_workbook_model_data,
    validate_workbook_archive,
)

_MAIN_NAMESPACE = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


def _write_workbook(path: Path, sheets: Sequence[Sequence[Sequence[object]]]) -> Path:
    """Write one worksheet per entry of ``sheets`` and close the workbook after saving."""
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
    """Write the sheet "Inputs" with the header (Design, Measure) and the row (2, 5)."""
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
    """Replace the first worksheet XML and keep the other archive members."""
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
    """Write a workbook whose header A1 is rich text and whose data row is (2, 5).

    Shared strings live in a separate archive member. Inline strings live inside one cell.
    Rich text stores several runs that OpenPyXL combines into one header value.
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
        self.worksheets = worksheets
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _RowsWorksheet:
    """Yield controlled rows as values or as cell objects."""

    def __init__(self, rows: Sequence[Sequence[object]]) -> None:
        self._rows = rows

    def iter_rows(self, *, values_only: bool, **_: object) -> Iterable[Sequence[object]]:
        if values_only:
            return iter(self._rows)
        return (tuple(SimpleNamespace(value=value) for value in row) for row in self._rows)


def _workbook_loader(workbook: _ClosingWorkbook) -> Callable[..., _ClosingWorkbook]:
    def load_workbook(**_: object) -> _ClosingWorkbook:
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
    field: str, value: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match=field):
        replace(InputLimits(), **{field: value})


def test_input_limits_mapping_is_read_only() -> None:
    values = InputLimits(maximum_rows=12).as_mapping()
    assert values["maximum_rows"] == 12
    with pytest.raises(TypeError):
        values["maximum_rows"] = 1  # type: ignore[index]


def _two_member_archive(path: Path) -> None:
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("first.xml", "x")
        archive.writestr("second.xml", "y")


def _duplicate_member_archive(path: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("same.xml", "x")
            archive.writestr("same.xml", "y")


def _compressible_archive(path: Path) -> None:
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
    path = tmp_path / "workbook.xlsx"
    write_archive(path)
    with pytest.raises(ValueError, match=token):
        validate_workbook_archive(path, limits)


@pytest.mark.parametrize("value", [np.array([[1 + 0j]]), np.array([[1 + 2j]], dtype=object)])
def test_model_data_rejects_complex_before_float_conversion(value: np.ndarray) -> None:
    with pytest.raises(ValueError, match="real"):
        WorkbookModelData(value, [[2]], ("x",), ("y",))
    with pytest.raises(ValueError, match="real"):
        WorkbookModelData([[1]], value, ("x",), ("y",))


def test_model_data_preserves_nan_and_owns_equal_real_samples() -> None:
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
    path = _design_measure_workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        node = root.find("{*}dimension")
        assert node is not None
        if dimension is None:
            root.remove(node)
        else:
            node.set("ref", dimension)

    _rewrite_worksheet(path, rewrite)
    info = preflight_workbook_worksheets(path, InputLimits())
    assert info[0].title == "Inputs"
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
    path = _design_measure_workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        cell = root.find(".//{*}c")
        assert cell is not None
        cell.set("r", coordinate)

    _rewrite_worksheet(path, rewrite)
    with pytest.raises(ValueError, match=token):
        preflight_workbook_worksheets(path, InputLimits(maximum_rows=3, maximum_columns=3))


def test_preflight_reports_uncached_formula_coordinates(tmp_path: Path) -> None:
    path = _design_measure_workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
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
    path = _design_measure_workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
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
    path = _design_measure_workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        cell = root.findall(".//{*}row")[-1].findall("{*}c")[0]
        ET.SubElement(cell, f"{{{_MAIN_NAMESPACE}}}f").text = "1+1"
        cell.find("{*}v").text = cached

    _rewrite_worksheet(path, rewrite)
    with pytest.raises(ValueError, match="formula at A2"):
        preflight_workbook_worksheets(path, InputLimits())


def test_streamed_cells_reject_before_broad_row_retention() -> None:
    """Two rows of three cells exceed the cell limit five at the second row."""

    class Sheet:
        def iter_rows(self, *, values_only: bool) -> Iterator[tuple[object, ...]]:
            yield (1, 2, 3)
            yield (4, 5, 6)
            raise AssertionError("reader consumed rows past the first excess row")

    rows = iter(iter_bounded_worksheet_rows(Sheet(), limits=InputLimits(maximum_cells=5)))
    assert next(rows) == (1, 2, 3)
    with pytest.raises(ValueError, match="maximum_cells"):
        next(rows)


def test_styled_read_only_cells_survive_bounded_iterator(tmp_path: Path) -> None:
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
    """A 64-character run and two combined 6-character runs both exceed eight characters."""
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
    """The runs 1234 and 5678 combine to exactly eight characters, at the limit."""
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
    tmp_path: Path, quantity_columns: object
) -> None:
    """Column one is the measure. Text "3" converts to 3, "bad" to NaN, and Booleans to 1 and 0."""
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
    path = _write_workbook(
        tmp_path / "model.xlsx", [(("x", "y"), (1, 2), (3, 4)), (("response",), (5,), (6,))]
    )
    data = read_workbook_model_data(path, has_header=True)
    assert_allclose(data.design_samples, [[1, 2], [3, 4]])
    assert_allclose(data.measure_samples, [[5], [6]])
    assert data.design_variable_names == ("x", "y")
    assert data.measure_names == ("response",)


def test_quantity_columns_preserve_requested_order(tmp_path: Path) -> None:
    path = _write_workbook(tmp_path / "model.xlsx", [(("A", "B", "C"), (1, 2, 3), (4, 5, 6))])
    data = read_workbook_model_data(path, has_header=True, quantity_columns=(2, 0))
    assert_allclose(data.design_samples, [[2], [5]])
    assert_allclose(data.measure_samples, [[3, 1], [6, 4]])
    assert data.design_variable_names == ("B",)
    assert data.measure_names == ("C", "A")


def test_headerless_workbook_retains_first_numeric_row(tmp_path: Path) -> None:
    path = _write_workbook(tmp_path / "model.xlsx", [((1, 10), (2, 20))])
    result = read_workbook_model_data(path, has_header=False, quantity_columns=[1])
    assert_allclose(result.design_samples, [[1], [2]], rtol=1e-12)
    assert_allclose(result.measure_samples, [[10], [20]], rtol=1e-12)
    with pytest.raises(ValueError, match="rows"):
        read_workbook_model_data(path, has_header=False, limits=InputLimits(maximum_rows=1))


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
    """Only one-sheet and two-sheet layouts with equal row counts define design-measure pairs."""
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
    tmp_path: Path, value: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="quantity_columns"):
        read_workbook_model_data(tmp_path / "absent.xlsx", has_header=True, quantity_columns=value)  # type: ignore[arg-type]


def test_out_of_range_quantity_column_is_rejected(tmp_path: Path) -> None:
    path = _write_workbook(tmp_path / "model.xlsx", [(("A", "B"), (1, 2))])
    with pytest.raises(ValueError, match="quantity_columns"):
        read_workbook_model_data(path, has_header=True, quantity_columns=2)


def test_reader_closes_workbook_after_success(tmp_path: Path) -> None:
    workbook = _ClosingWorkbook([_RowsWorksheet((("x",), (2,)))])
    data = read_workbook_model_data(
        tmp_path / "model.xlsx", has_header=True, workbook_loader=_workbook_loader(workbook)
    )
    assert_allclose(data.design_samples, [[2]])
    assert workbook.closed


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
    tmp_path: Path, worksheets: list[_RowsWorksheet], options: dict[str, object], token: str
) -> None:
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
    with pytest.raises(TypeError, match="workbook_loader"):
        read_workbook_model_data(tmp_path / "absent.xlsx", has_header=True, workbook_loader=3)  # type: ignore[arg-type]
