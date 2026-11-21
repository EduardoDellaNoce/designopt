# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check input limits, bounded workbook reading, and model data records.

A workbook is a ZIP archive of Extensible Markup Language (XML) members: an Excel Open XML
workbook (XLSX) or an OpenDocument spreadsheet (``.ods``). The readers check the archive and
the worksheet XML against ``InputLimits`` before they load cells. Tiny real workbooks,
hand-written OpenDocument archives, and rewritten XML members supply the controlled inputs.
"""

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
    """Save controlled worksheet rows to a workbook and close the writer.

    Parameters
    ----------
    path : Path
        Workbook output path within the temporary test directory.
    sheets : Sequence[Sequence[Sequence[_CellValue]]]
        Worksheet sequence containing row sequences of valid workbook cell values.

    Returns
    -------
    Path
        Path to the saved workbook.

    Notes
    -----
    Each entry defines one sheet in order. Small rectangular rows make expected design and measure
    pairs explicit.
    """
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
    """Save an Inputs sheet with the header Design, Measure and numeric row 2, 5.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for the workbook.

    Returns
    -------
    Path
        Path to samples.xlsx in the supplied temporary directory.

    Notes
    -----
    The two-row, two-column layout gives explicit coordinates for later worksheet-XML mutations.
    """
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
    """Transform the first worksheet XML while retaining all other ZIP members.

    Parameters
    ----------
    path : Path
        Existing controlled workbook archive to rewrite in place.
    transform : Callable[[ET.Element], None]
        Callback that mutates the parsed first worksheet element and returns no value.

    Returns
    -------
    None
        No value. Rewrites the workbook at path after the transform mutates its parsed worksheet
        tree.

    Notes
    -----
    Tests alter controlled XML metadata independently of the stored numeric cells. This helper
    expects xl/worksheets/sheet1.xml.
    """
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
    """Save a controlled workbook with rich-text header A1 and numeric row 2, 5.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned directory for the workbook.
    encoding : str
        The shared or inline text-storage case.
    runs : tuple[str, ...]
        Text runs concatenated into the first header entry.
    phonetic : str
        Optional pronunciation annotation, excluded from the resolved text budget.
    extra_entry : str
        Optional separate shared-string entry, which has its own text budget.

    Returns
    -------
    Path
        Path to encoded.xlsx in the supplied temporary directory.

    Notes
    -----
    Shared strings occupy a separate ZIP member; inline strings occupy the cell. Rich-text runs form
    one resolved header. Fixture strings are trusted XML text.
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
        """Store controlled sheets and initialize the workbook closure marker.

        Parameters
        ----------
        worksheets : Sequence[_RowsWorksheet]
            Controlled worksheet objects returned to the reader in order.

        Returns
        -------
        None
            No value. Sets worksheets and initializes closed to false.

        Notes
        -----
        The injected workbook avoids a real loader while preserving observable resource ownership.
        """
        self.worksheets = worksheets
        self.closed = False

    def close(self) -> None:
        """Mark the controlled workbook as closed.

        No input arguments.

        Returns
        -------
        None
            No value. Sets closed to true.

        Notes
        -----
        The marker makes reader cleanup observable on success and failure.
        """
        self.closed = True


class _RowsWorksheet:
    """Yield controlled rows as values or as cell objects."""

    def __init__(self, rows: Sequence[Sequence[_CellValue]]) -> None:
        """Retain controlled cell-value rows for later iteration.

        Parameters
        ----------
        rows : Sequence[Sequence[_CellValue]]
            Finite row sequence of controlled workbook cell values, including malformed validation
            cases.

        Returns
        -------
        None
            No value. Stores rows without changing their order.

        Notes
        -----
        The fixture retains the supplied values rather than normalizing them before reader
        validation.
        """
        self._rows = rows

    def iter_rows(
        self, *, values_only: bool, **_: object
    ) -> Iterable[Sequence[_CellValue | SimpleNamespace]]:
        """Expose controlled rows as values or simple cell-like objects.

        Parameters
        ----------
        values_only : bool
            Whether to return raw values instead of wrapping each value as a cell.
        **_ : object
            Unused workbook iteration controls accepted by the fixture.

        Returns
        -------
        Iterable[Sequence[_CellValue | SimpleNamespace]]
            Iterable of value sequences when values_only is true, or cell-like objects with value
            attributes otherwise.

        Notes
        -----
        This replacement models only the reader-facing iteration protocol; it does not parse XML or
        interpret styles.
        """
        if values_only:
            return iter(self._rows)
        return (tuple(SimpleNamespace(value=value) for value in row) for row in self._rows)


def _workbook_loader(workbook: _ClosingWorkbook) -> Callable[..., _ClosingWorkbook]:
    """Build a loader that returns one controlled workbook.

    Parameters
    ----------
    workbook : _ClosingWorkbook
        Controlled workbook instance for the reader to acquire and close.

    Returns
    -------
    Callable[..., _ClosingWorkbook]
        Callable that accepts reader keyword options and returns the supplied workbook.

    Notes
    -----
    Injecting the dependency makes closure observable without a real file or OpenPyXL loader.
    """

    def load_workbook(**_: object) -> _ClosingWorkbook:
        """Return the captured controlled workbook without reading a file.

        Parameters
        ----------
        **_ : object
            Reader loader keyword arguments, deliberately unused by the injected dependency.

        Returns
        -------
        _ClosingWorkbook
            The same _ClosingWorkbook instance supplied to the factory.

        Notes
        -----
        Ignoring loader options is intentional; the enclosing test checks reader validation and
        cleanup.
        """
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
    """Check input limits reject boolean nonpositive and infinite values.

    Parameters
    ----------
    field : str
        InputLimits field with the invalid value supplied by this case.
    value : bool | int | float
        Raw input value supplied by the stated valid or invalid parameterized case.
    error : type[Exception]
        Expected exception class for this invalid input case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Counts require positive non-Boolean integers; compression ratios require finite positive
    numbers. Each case names its invalid field.

    Regression: Input limits must reject Boolean, nonpositive, and infinite values.
    """
    with pytest.raises(error, match=field):
        replace(InputLimits(), **{field: value})


def test_input_limits_mapping_is_read_only() -> None:
    """Check input limits mapping is read only.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The mapping exposes the configured row limit twelve and rejects assignment.

    Regression: Input-limit mappings must not permit mutation of recorded policy values.
    """
    values = InputLimits(maximum_rows=12).as_mapping()
    assert values["maximum_rows"] == 12
    with pytest.raises(TypeError):
        values["maximum_rows"] = 1  # type: ignore[index]


def _two_member_archive(path: Path) -> None:
    """Write a compressed ZIP archive with two distinct one-byte members.

    Parameters
    ----------
    path : Path
        Temporary archive destination.

    Returns
    -------
    None
        No value. Writes first.xml and second.xml at path.

    Notes
    -----
    A one-member limit must reject this fixture before workbook parsing.
    """
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("first.xml", "x")
        archive.writestr("second.xml", "y")


def _duplicate_member_archive(path: Path) -> None:
    """Write a compressed ZIP archive with two entries named same.xml.

    Parameters
    ----------
    path : Path
        Temporary archive destination.

    Returns
    -------
    None
        No value. Writes duplicate member names at path.

    Notes
    -----
    Only the writer's expected duplicate-name warning is suppressed; warning filters are restored on
    exit.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("same.xml", "x")
            archive.writestr("same.xml", "y")


def _compressible_archive(path: Path) -> None:
    """Write a ZIP archive containing twenty thousand ``0`` characters.

    Parameters
    ----------
    path : Path
        Temporary archive destination.

    Returns
    -------
    None
        No value. Writes the compressed member large.xml at path.

    Notes
    -----
    Repeated bytes give a high expansion ratio and a known uncompressed size of 20,000 bytes.
    """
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
    """Check workbook archive preflight rejects members and expansion.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.
    write_archive : Callable[[Path], None]
        Fixture writer for the selected member-count or expansion violation.
    limits : InputLimits
        Resource policy exceeded by the controlled archive.
    token : str
        Expected regular-expression fragment in the parameter's error message.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Controlled ZIP fixtures exceed one declared member, ratio, or expanded-byte limit, or repeat the
    same member name.

    Regression: Archive preflight must reject duplicate, excessive, or expanding members.
    """
    path = tmp_path / "workbook.xlsx"
    write_archive(path)
    with pytest.raises(ValueError, match=token):
        validate_workbook_archive(path, limits)


@pytest.mark.parametrize("value", [np.array([[1 + 0j]]), np.array([[1 + 2j]], dtype=object)])
def test_model_data_rejects_complex_before_float_conversion(value: np.ndarray) -> None:
    """Check model data rejects complex before float conversion.

    Parameters
    ----------
    value : numpy.ndarray
        Raw input value supplied by the stated valid or invalid parameterized case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Both complex dtype and complex object entries are invalid, even with a zero imaginary part.

    Regression: Complex workbook values must fail before real conversion.
    """
    with pytest.raises(ValueError, match="real"):
        WorkbookModelData(value, [[2]], ("x",), ("y",))
    with pytest.raises(ValueError, match="real"):
        WorkbookModelData([[1]], value, ("x",), ("y",))


def test_model_data_preserves_nan_and_owns_equal_real_samples() -> None:
    """Check model data preserves NaN and owns equal real samples.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Missing numeric samples remain NaN. Valid real records compare by content and expose read-only
    design arrays.

    Regression: Workbook records must retain NaN samples and own immutable equal-valued arrays.
    """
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
    """Check missing or understated dimensions preserve numeric content.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.
    dimension : str | None
        Parameterized declared dimension or workbook metadata, including invalid cases.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Coordinates in the worksheet XML establish the actual 2-by-2 extent, independent of the optional
    dimension declaration.

    Regression: Incorrect dimension metadata must not hide stored numeric cells.
    """
    path = _design_measure_workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        """Remove or understate the controlled worksheet dimension declaration.

        Parameters
        ----------
        root : ET.Element
            Parsed worksheet XML element from the controlled workbook.

        Returns
        -------
        None
            No value. Mutates the dimension metadata without moving stored cells.

        Notes
        -----
        The captured dimension is None or A1:A1, while the actual cell extent remains A1:B2.
        """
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
    """Check coordinate preflight rejects sparse extents before materialization.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.
    coordinate : str
        Sparse cell reference that exceeds the allowed row or column extent.
    token : str
        Expected regular-expression fragment in the parameter's error message.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A999999 exceeds three rows and ZZZZ1 exceeds three columns despite the tiny number of stored
    cells.

    Regression: Sparse worksheet coordinates must fail extent limits before materialization.
    """
    path = _design_measure_workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        """Move the first stored cell reference beyond a declared worksheet limit.

        Parameters
        ----------
        root : ET.Element
            Parsed worksheet XML element; the captured coordinate selects the invalid extent.

        Returns
        -------
        None
            No value. Replaces the first cell's coordinate attribute.

        Notes
        -----
        Sparse high coordinates must count toward extents before any large rectangular grid is
        allocated.
        """
        cell = root.find(".//{*}c")
        assert cell is not None
        cell.set("r", coordinate)

    _rewrite_worksheet(path, rewrite)
    with pytest.raises(ValueError, match=token):
        preflight_workbook_worksheets(path, InputLimits(maximum_rows=3, maximum_columns=3))


def test_preflight_reports_uncached_formula_coordinates(tmp_path: Path) -> None:
    """Check preflight reports uncached formula coordinates.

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
    Both A2 and B2 contain formulas, but only A2 has blank cached content.

    Regression: Formula preflight must distinguish all formulas from formulas without usable caches.
    """
    path = _design_measure_workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        """Add two formulas and erase only the first formula's numeric cache.

        Parameters
        ----------
        root : ET.Element
            Parsed worksheet XML element containing the controlled numeric data row.

        Returns
        -------
        None
            No value. Adds formulas at A2 and B2 and makes the A2 cache whitespace-only.

        Notes
        -----
        Formula presence and usable cached numeric content are separate facts.
        """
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
    """Check preflight reports formula locations without explicit cell references.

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
    Row and column sequence still locates the uncached first data formula at A2.

    Regression: Formula locations must be inferred when cell references are omitted.
    """
    path = _design_measure_workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        """Remove cell references and create an uncached first-column formula.

        Parameters
        ----------
        root : ET.Element
            Parsed worksheet XML element containing the controlled data row.

        Returns
        -------
        None
            No value. Mutates the data-row cells and removes the first cache value.

        Notes
        -----
        Ordered worksheet cells still imply coordinate A2 even without explicit reference
        attributes.
        """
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
    """Check preflight rejects unusable numeric formula cache.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.
    cached : str
        Malformed or nonfinite cached numeric formula text.

    Returns
    -------
    None
        No value.

    Notes
    -----
    NaN, Infinity, and invalid text cannot serve as a finite numeric formula result at A2.

    Regression: Nonfinite or malformed numeric formula caches must fail with the cell location.
    """
    path = _design_measure_workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        """Add a formula with the captured malformed or nonfinite numeric cache.

        Parameters
        ----------
        root : ET.Element
            Parsed worksheet XML element containing the controlled first data cell.

        Returns
        -------
        None
            No value. Changes the first data cell's formula and cached text.

        Notes
        -----
        A numeric formula cache must resolve to a finite real value; NaN, Infinity, and invalid text
        do not.
        """
        cell = root.findall(".//{*}row")[-1].findall("{*}c")[0]
        ET.SubElement(cell, f"{{{_MAIN_NAMESPACE}}}f").text = "1+1"
        cell.find("{*}v").text = cached

    _rewrite_worksheet(path, rewrite)
    with pytest.raises(ValueError, match="formula at A2"):
        preflight_workbook_worksheets(path, InputLimits())


def test_streamed_cells_reject_before_broad_row_retention() -> None:
    """Check streamed cells reject before broad row retention.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Two rows of three cells exceed the cell limit five at the second row.

    Regression: Cell-limit failure must occur before consuming later streamed rows.
    """

    class Sheet:
        """Expose two controlled rows and detect reading past the first excess cell budget."""

        def iter_rows(self, *, values_only: bool) -> Iterator[tuple[int, ...]]:
            """Yield two three-cell rows and fail if the reader requests any later row.

            Parameters
            ----------
            values_only : bool
                Reader iteration mode; the controlled fixture returns values in either case.

            Yields
            ------
            tuple[int, ...]
                Integer tuples (1, 2, 3) and (4, 5, 6), then raises AssertionError.

            Notes
            -----
            A five-cell budget must stop at row two before resuming this generator again.
            """
            yield (1, 2, 3)
            yield (4, 5, 6)
            raise AssertionError("reader consumed rows past the first excess row")

    rows = iter(iter_bounded_worksheet_rows(Sheet(), limits=InputLimits(maximum_cells=5)))
    assert next(rows) == (1, 2, 3)
    with pytest.raises(ValueError, match="maximum_cells"):
        next(rows)


def test_styled_read_only_cells_survive_bounded_iterator(tmp_path: Path) -> None:
    """Check styled read only cells survive bounded iterator.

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
    Requesting values_only=False keeps the fill color FF12AB34 and numeric value two together.

    Regression: Bounded read-only iteration must preserve style-bearing cell objects.
    """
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
    """Check workbook preflight rejects oversized resolved text.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.
    encoding : str
        Shared-string or inline-string worksheet representation.
    runs : tuple[str, ...]
        Rich-text runs whose combined resolved text exceeds eight characters.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A 64-character run and two combined 6-character runs both exceed eight characters.

    Regression: Resolved rich-text strings must obey limits for both shared and inline storage.
    """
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
    """Check workbook text limit resets per entry and excludes phonetic annotations.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.
    encoding : str
        Shared-string or inline-string worksheet representation.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The runs 1234 and 5678 combine to exactly eight characters, at the limit.

    Regression: Text budgets must apply per resolved entry and exclude phonetic annotations.
    """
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
    """Check one sheet uses zero based quantity columns.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.
    quantity_columns : int | tuple[int, ...]
        Zero-based measure-column selector, supplied as scalar one or a one-entry tuple.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Column one is the measure. Text "3" converts to 3, "bad" to NaN, and Booleans to 1 and 0.

    Regression: One-sheet splitting must use zero-based columns and preserve numeric coercion rules.
    """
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
    """Check two sheets are design then measure.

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
    The first sheet supplies the two design columns, and the second supplies one measure column with
    the same two rows.

    Regression: Two-sheet reading must pair design rows with measure rows in sheet order.
    """
    path = _write_workbook(
        tmp_path / "model.xlsx", [(("x", "y"), (1, 2), (3, 4)), (("response",), (5,), (6,))]
    )
    data = read_workbook_model_data(path, has_header=True)
    assert_allclose(data.design_samples, [[1, 2], [3, 4]])
    assert_allclose(data.measure_samples, [[5], [6]])
    assert data.design_variable_names == ("x", "y")
    assert data.measure_names == ("response",)


def test_quantity_columns_preserve_requested_order(tmp_path: Path) -> None:
    """Check quantity columns preserve requested order.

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
    Selecting columns two then zero gives measure names C, A and leaves column B as the design
    output.

    Regression: Quantity-column selection must preserve the caller's requested order.
    """
    path = _write_workbook(tmp_path / "model.xlsx", [(("A", "B", "C"), (1, 2, 3), (4, 5, 6))])
    data = read_workbook_model_data(path, has_header=True, quantity_columns=(2, 0))
    assert_allclose(data.design_samples, [[2], [5]])
    assert_allclose(data.measure_samples, [[3, 1], [6, 4]])
    assert data.design_variable_names == ("B",)
    assert data.measure_names == ("C", "A")


def test_headerless_workbook_retains_first_numeric_row(tmp_path: Path) -> None:
    """Check headerless workbook retains first numeric row.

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
    Without a header, both numeric rows are data; a one-row limit must reject the second row.

    Regression: Headerless reading must retain the first numeric row and enforce row limits.
    """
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
    """Check that the workbook import reports invalid and complete data rows.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for the workbook.
    sheets : Sequence[Sequence[Sequence[_CellValue]]]
        Worksheet rows in workbook order: one sheet with measure columns, or a design sheet
        and a measure sheet.
    has_header : bool
        Whether the first row of each sheet holds names.
    quantity_columns : tuple[int, ...]
        Zero-based measure columns of the one-sheet cases. The two-sheet case ignores them.
    expected : dict
        Expected matrices and the five row diagnostics, as zero-based data-row indices.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The text ``"bad"`` and ``"x"`` cannot be parsed, so they become NaN, and the text
    ``"inf"`` becomes positive infinity. Each nonfinite cell makes its data row invalid for
    its matrix and lists the row under its column. The complete rows are the rows without
    such a cell. Data-row 0 is the first row after the header, so a header never shifts an
    index.

    Regression: the import must report the rows that complete-case fitting will drop, with
    zero-based data-row indices that skip the header.
    """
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
    """Check real workbook with undefined pairing is rejected.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.
    sheets : list[tuple[tuple[int, ...], ...]]
        Three-sheet or unequal-row workbook layout that cannot define paired data.
    token : str
        Expected regular-expression fragment in the parameter's error message.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Only one-sheet and two-sheet layouts with equal row counts define design-measure pairs.

    Regression: Undefined sheet layouts must fail instead of inventing design-measure pairs.
    """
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
    """Check quantity validation precedes workbook access.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.
    value : int | float | complex | str | tuple[int, ...]
        Raw input value supplied by the stated valid or invalid parameterized case.
    error : type[Exception]
        Expected exception class for this invalid input case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Negative, fractional, nonfinite, complex, string, and duplicate selectors are invalid. The
    absent path ensures filesystem errors cannot hide selector validation.

    Regression: Quantity-column validation must occur before any workbook access.
    """
    with pytest.raises(error, match="quantity_columns"):
        read_workbook_model_data(tmp_path / "absent.xlsx", has_header=True, quantity_columns=value)  # type: ignore[arg-type]


def test_out_of_range_quantity_column_is_rejected(tmp_path: Path) -> None:
    """Check out of range quantity column is rejected.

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
    A two-column workbook has indices zero and one; index two is outside its domain.

    Regression: Out-of-range quantity selectors must fail instead of silently dropping an output.
    """
    path = _write_workbook(tmp_path / "model.xlsx", [(("A", "B"), (1, 2))])
    with pytest.raises(ValueError, match="quantity_columns"):
        read_workbook_model_data(path, has_header=True, quantity_columns=2)


def test_reader_closes_workbook_after_success(tmp_path: Path) -> None:
    """Check reader closes workbook after success.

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
    The injected loader supplies a controlled workbook, so closure is observed without depending on
    an operating-system file lock.

    Regression: Successful workbook reads must close the supplied workbook.
    """
    workbook = _ClosingWorkbook([_RowsWorksheet((("x",), (2,)))])
    data = read_workbook_model_data(
        tmp_path / "model.xlsx", has_header=True, workbook_loader=_workbook_loader(workbook)
    )
    assert_allclose(data.design_samples, [[2]])
    assert workbook.closed


def test_supplied_loader_complex_cell_becomes_unavailable(tmp_path: Path) -> None:
    """Check a ``numpy.complex64`` cell from a supplied loader becomes NaN without a warning.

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
    ``float(numpy.complex64(1 + 2j))`` gives 1.0 and drops ``2j`` with a ``ComplexWarning``.
    A Python ``complex`` cell already gives NaN, so every complex form must give the same
    unavailable marker.

    Regression: A complex64 cell must not become the real number 1.0.
    """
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
    """Check reader closes workbook after validation failure.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.
    worksheets : list[_RowsWorksheet]
        Controlled sheets that trigger the selected reader validation failure.
    options : dict[str, int | InputLimits]
        Parameterized option mapping or control value for the stated validation case.
    token : str
        Expected regular-expression fragment in the parameter's error message.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Invalid column range, sheet count, row pairing, row limit, and text limit all occur after loader
    acquisition and must release it.

    Regression: Validation failures must still close the supplied workbook.
    """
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
    """Check noncallable loader is rejected before workbook access.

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
    The integer three cannot load a workbook; the named type error must precede the absent-file
    error.

    Regression: A noncallable loader must fail before trying the workbook path.
    """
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
    """Return a text cell element with one paragraph.

    Parameters
    ----------
    text : str
        Paragraph text without markup.
    attributes : str, default=""
        Further cell attributes, such as a style name.

    Returns
    -------
    str
        ``table:table-cell`` element text.
    """
    return f"<table:table-cell {_STRING} {attributes}><text:p>{text}</text:p></table:table-cell>"


def _number_cell(value: str, attributes: str = "") -> str:
    """Return a float cell element.

    Parameters
    ----------
    value : str
        Decimal text of ``office:value``.
    attributes : str, default=""
        Further cell attributes, such as a repeat count.

    Returns
    -------
    str
        ``table:table-cell`` element text.
    """
    return f'<table:table-cell office:value-type="float" office:value="{value}" {attributes}/>'


def _row(*cells: str, attributes: str = "") -> str:
    """Return a row element of cell elements without white space between them.

    Parameters
    ----------
    *cells : str
        Cell element texts.
    attributes : str, default=""
        Row attributes, such as a repeat count.

    Returns
    -------
    str
        ``table:table-row`` element text.
    """
    return f"<table:table-row {attributes}>{''.join(cells)}</table:table-row>"


def _sheet(name: str, *rows: str) -> str:
    """Return a named ``table:table`` element.

    Parameters
    ----------
    name : str
        Sheet name.
    *rows : str
        Row element texts.

    Returns
    -------
    str
        ``table:table`` element text.
    """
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
    name : str
        Sheet name.
    maximum_row, maximum_column : int
        Preflight extent.
    formula_coordinates, uncached_formula_coordinates, error_coordinates : tuple[str, ...]
        A1 coordinates of the formula, uncached formula, and error cells.
    rows : tuple[tuple[_ExpectedCell, ...], ...]
        Parser grid from cell A1.
    fills : Mapping[str, str]
        ``#rrggbb`` fill of each filled cell of the grid, keyed by its A1 coordinate.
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
    name : str
        Case name of the reference vector.
    content_xml : str
        Text of ``content.xml``.
    styles_xml : str | None
        Text of ``styles.xml``, or ``None`` for no member.
    mimetype : str
        Text of ``mimetype``.
    manifest_xml : str | None
        Text of ``META-INF/manifest.xml``, or ``None`` for no member.
    fill_worksheets : tuple[str, ...]
        Sheets whose fills are resolved.
    sheets : tuple[_SheetCells, ...]
        Expected sheets of a valid case.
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
        "values",
        _VALUES_CONTENT,
        fill_worksheets=("Values",),
        sheets=(_SheetCells("Values", 7, 7, ("E3", "F3"), ("F3",), ("D3",), _VALUES_ROWS),),
    ),
    _OpenDocumentCase(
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
        "whitespace-in-row",
        content_text(_sheet("Data", f"<table:table-row> {_number_cell('1')}</table:table-row>")),
        parse_error=True,
    ),
)


def _cell_kind(cell: OpenDocumentCell) -> _ExpectedCell:
    """Return the vector cell kind of one loaded cell.

    Parameters
    ----------
    cell : OpenDocumentCell
        Loaded cell.

    Returns
    -------
    _ExpectedCell
        ``("empty",)``, ``("number", value)``, ``("text", value)``, ``("bool", value)``,
        ``("date-time",)``, or ``("error", value)``.
    """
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
    """An ``.ods`` archive gives the contract values, records, and fills, or its shared error.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the archive.
    case : _OpenDocumentCase
        One case of ``G332-opendocument-cells.json``; the reference vector is written from
        these cases.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    ``values`` keeps the blank first row and column, reads a whole number as ``100.0``, joins
    two paragraphs with a line feed and expands ``text:s text:c="3"`` to three spaces, ignores
    the annotation of a number, marks the error cell ``D3``, and records the formula cells
    ``E3`` and ``F3``, of which ``F3`` has no saved result. Its styled blank area after the
    values adds nothing to the extent of 7 rows and 7 columns. ``two-sheets`` keeps the
    document order. ``fills`` resolves ``ce1`` directly, ``ce2`` through its common parent
    ``Bad`` of ``styles.xml``, the blank ``F1`` inside the extent, and no fill for
    ``transparent``, the cycle ``ce4``/``ce5``, the missing parent of ``ce6``, and the styled
    blank ``G2`` beyond the extent. The other cases fail with the shared messages; white space
    between the cells of a row fails in the parser.

    Regression: an ``.ods`` value, error cell, uncached formula, fill, or format check differs
    from the contract or from DesignOptRs.
    """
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
    """Return a ``content.xml`` text for one preflight-limit archive.

    Parameters
    ----------
    tables : str
        ``table:table`` elements.

    Returns
    -------
    str
        Complete document text.
    """
    return content_text(tables)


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
            InputLimits(maximum_string_length=1_000, maximum_archive_expanded_bytes=50_000),
            "workbook text exceeds maximum_archive_expanded_bytes",
        ),
        (
            _ods_limit_case(
                _sheet("Grid", _row(_number_cell("1", 'table:number-columns-repeated="20000"')))
            ),
            InputLimits(maximum_columns=20_000, maximum_cells=50_000),
            "the .ods sheet 'Grid' has a value beyond row 1,048,576 or column 16,384",
        ),
    ],
    ids=["columns", "cells", "sheets-together", "spaces", "total-text", "grid"],
)
def test_opendocument_preflight_bounds_repeats_and_text_before_parsing(
    tmp_path: Path, content: str, limits: InputLimits, message: str
) -> None:
    """The preflight rejects repeats and texts that expand beyond the limits, before parsing.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the archive.
    content : str
        Text of ``content.xml``.
    limits : InputLimits
        Limits of the case.
    message : str
        Expected error message.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each archive is a few hundred bytes. With 8 columns, 40 cells, and 16 characters: one value
    repeated over 9 columns; a row of 6 values repeated 7 times (42 cells); two sheets of 5 by
    6 values, each inside the per-sheet bound of 40 cells but 60 together, which matters because
    the parser builds every sheet at once; and ``text:c="20"`` spaces in one cell. A
    1,000-character text repeated over 10 columns and 10 rows holds 100,000 characters, above
    the 50,000 total. One value repeated over 20,000 columns lies beyond the grid of 16,384
    columns, which the parser would truncate without an error, so the grid rule raises even
    with limits that admit the extent. ``preflight_opendocument_worksheets`` never parses, so
    each rejection happens before the parser runs.

    Regression: a short file expands beyond the limits, or the parser truncates a sheet
    without an error.
    """
    path = write_opendocument(tmp_path / "limits.ods", content)
    with pytest.raises(ValueError) as raised:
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
    """An ``.ods`` model-data workbook gives the matrices and names of the same ``.xlsx`` table.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns both workbooks.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The ``model-data`` case of ``G332-opendocument-readers.json``. Column 1, ``q``, holds the
    measures, so ``x1`` and ``x2`` are the designs. The text ``abc`` and the blank ``q`` cell
    give NaN in both formats.

    Regression: the two formats give different training data.
    """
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
