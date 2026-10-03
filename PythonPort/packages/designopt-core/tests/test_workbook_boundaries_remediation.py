"""Workbook numeric boundaries and bounded XLSX materialization behavior.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import openpyxl
import pytest

from designopt.core.io import (
    WorkbookModelData,
    WorkbookReadLimits,
    iter_bounded_worksheet_rows,
    preflight_workbook_worksheets,
    read_workbook_model_data,
)


def _workbook(tmp_path: Path) -> Path:
    """Write a tiny two-column numeric worksheet controlled by the test."""
    path = tmp_path / "samples.xlsx"
    workbook = openpyxl.Workbook()
    workbook.active.title = "Inputs"
    workbook.active.append(["Design", "Measure"])
    workbook.active.append([2.0, 5.0])
    workbook.save(path)
    workbook.close()
    return path


def _rewrite_worksheet(path: Path, transform: Callable[[ET.Element], None]) -> None:
    """Replace only the fixture's worksheet XML while preserving archive members."""
    with ZipFile(path) as archive:
        members = [(member, archive.read(member.filename)) for member in archive.infolist()]
    with ZipFile(path, "w") as archive:
        for member, data in members:
            if member.filename == "xl/worksheets/sheet1.xml":
                root = ET.fromstring(data)
                transform(root)
                data = ET.tostring(root)
            archive.writestr(member, data)


@pytest.mark.parametrize("value", [np.array([[1 + 0j]]), np.array([[1 + 2j]], dtype=object)])
def test_model_data_rejects_complex_before_float_conversion(value: np.ndarray) -> None:
    """Raw complex design and response entries reject rather than lose imaginary parts."""
    with pytest.raises(ValueError, match="real"):
        WorkbookModelData(value, [[2]], ("x",), ("y",))
    with pytest.raises(ValueError, match="real"):
        WorkbookModelData([[1]], value, ("x",), ("y",))


def test_model_data_preserves_nan_and_owns_equal_real_samples() -> None:
    """Unavailable NaN cells survive, while ordinary equal records compare by value."""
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
    """Coordinate preflight keeps values outside missing or understated dimension metadata."""
    path = _workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        """Alter only the declared fixture dimension."""
        node = root.find("{*}dimension")
        assert node is not None
        if dimension is None:
            root.remove(node)
        else:
            node.set("ref", dimension)

    _rewrite_worksheet(path, rewrite)
    info = preflight_workbook_worksheets(path, WorkbookReadLimits())
    assert info[0].title == "Inputs"
    assert info[0].maximum_row == 2 and info[0].maximum_column == 2
    result = read_workbook_model_data(path, has_header=True, quantity_columns=[1])
    np.testing.assert_allclose(result.design_samples, [[2]], atol=1e-12)
    np.testing.assert_allclose(result.measure_samples, [[5]], atol=1e-12)


@pytest.mark.parametrize(
    "coordinate,token", [("A999999", "maximum_rows"), ("ZZZZ1", "maximum_columns")]
)
def test_coordinate_preflight_rejects_sparse_extents_before_materialization(
    tmp_path: Path, coordinate: str, token: str
) -> None:
    """A tiny sparse XML fixture cannot cause an oversized dense worksheet expansion."""
    path = _workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        """Move one populated cell beyond a controlled budget."""
        cell = root.find(".//{*}c")
        assert cell is not None
        cell.set("r", coordinate)

    _rewrite_worksheet(path, rewrite)
    with pytest.raises(ValueError, match=token):
        preflight_workbook_worksheets(path, WorkbookReadLimits(maximum_rows=3, maximum_columns=3))


def test_preflight_reports_uncached_formula_coordinates(tmp_path: Path) -> None:
    """Formula diagnostics identify numeric cells requiring recalculation by consumers."""
    path = _workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        """Create one cached and one uncached formula in the tiny fixture."""
        cells = root.findall(".//{*}row")[-1].findall("{*}c")
        for cell in cells:
            ET.SubElement(
                cell, "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}f"
            ).text = "1+1"
        cells[0].find("{*}v").text = "  "

    _rewrite_worksheet(path, rewrite)
    info = preflight_workbook_worksheets(path, WorkbookReadLimits())[0]
    assert info.uncached_formula_coordinates == frozenset({"A2"})
    assert info.formula_coordinates == frozenset({"A2", "B2"})


def test_streamed_cells_reject_before_broad_row_retention() -> None:
    """A cell cap fails at the first excess rectangular row even without dimensions."""

    class Sheet:
        """Yield a finite prefix followed by a sentinel forbidden read."""

        def iter_rows(self, *, values_only: bool) -> Iterator[tuple[object, ...]]:
            """Supply two rows then fail if the reader ignores the cell cap."""
            yield (1, 2, 3)
            yield (4, 5, 6)
            raise AssertionError("reader consumed rows past the first excess row")

    rows = iter(iter_bounded_worksheet_rows(Sheet(), limits=WorkbookReadLimits(maximum_cells=5)))
    assert next(rows) == (1, 2, 3)
    with pytest.raises(ValueError, match="maximum_cells"):
        next(rows)


def test_styled_read_only_cells_survive_bounded_iterator(tmp_path: Path) -> None:
    """A consumer may inspect cell colors without materializing a normal worksheet."""
    path = _workbook(tmp_path)
    workbook = openpyxl.load_workbook(path)
    workbook.active["A2"].fill = openpyxl.styles.PatternFill(fill_type="solid", fgColor="FF12AB34")
    workbook.save(path)
    workbook.close()
    info = preflight_workbook_worksheets(path, WorkbookReadLimits())[0]
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = tuple(
            iter_bounded_worksheet_rows(
                workbook.active, limits=WorkbookReadLimits(), info=info, values_only=False
            )
        )
        assert rows[1][0].fill.fgColor.rgb == "FF12AB34"
        assert rows[1][0].value == 2
    finally:
        workbook.close()


@pytest.mark.parametrize("cached", ["NaN", "Infinity", "invalid"])
def test_preflight_rejects_unusable_numeric_formula_cache(tmp_path: Path, cached: str) -> None:
    """Malformed numeric formula caches fail with location before OpenPyXL numeric parsing."""
    path = _workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        """Place an unusable numeric cache in one controlled formula cell."""
        cell = root.findall(".//{*}row")[-1].findall("{*}c")[0]
        ET.SubElement(
            cell, "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}f"
        ).text = "1+1"
        cell.find("{*}v").text = cached

    _rewrite_worksheet(path, rewrite)
    with pytest.raises(ValueError, match="formula at A2"):
        preflight_workbook_worksheets(path, WorkbookReadLimits())


def test_preflight_reports_formula_locations_without_explicit_cell_references(
    tmp_path: Path,
) -> None:
    """Implicit XLSX cell coordinates retain actionable formula metadata."""
    path = _workbook(tmp_path)

    def rewrite(root: ET.Element) -> None:
        """Remove cell references and create an uncached formula in the fixture."""
        cells = root.findall(".//{*}row")[-1].findall("{*}c")
        for cell in cells:
            cell.attrib.pop("r")
        ET.SubElement(
            cells[0], "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}f"
        ).text = "1+1"
        cells[0].find("{*}v").text = None

    _rewrite_worksheet(path, rewrite)
    info = preflight_workbook_worksheets(path, WorkbookReadLimits())[0]
    assert info.formula_coordinates == frozenset({"A2"})
    assert info.uncached_formula_coordinates == frozenset({"A2"})
