"""Test the Box X-Ray workbook reader.

The reader parses a five-sheet Excel workbook (XLSX) into a domain and a session. It validates
the complete workbook before it changes supplied objects. Resource limits reject oversized
archives, sheets, and themes before the reader allocates their contents.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
from numpy.testing import assert_allclose
from openpyxl import Workbook
from openpyxl.styles import Color, PatternFill

from designopt.core import DesignEvaluation, InputLimits
from designopt.sso.xray import (
    DesignVariable,
    XRayDomain,
    XRayResourceLimits,
    XRaySession,
    parse_xray_workbook,
)


class _DeficitEvaluator:
    """Evaluate a quadratic performance requirement with no physical constraints."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        performance = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(performance, np.empty((samples.shape[0], 0)))


def _variables() -> tuple[DesignVariable, ...]:
    """Return two bounded design variables with distinct display metadata."""
    return (
        DesignVariable("x", 0, 10, 2, 8, description="first", unit="m"),
        DesignVariable("y", -1, 1, -0.5, 0.5, display_name="Y"),
    )


_FIXTURE_THEME = b"""
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <a:themeElements><a:clrScheme name="fixture">
    <a:dk1><a:srgbClr val="000000"/></a:dk1>
    <a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>
    <a:dk2><a:srgbClr val="111111"/></a:dk2>
    <a:lt2><a:srgbClr val="EEEEEE"/></a:lt2>
    <a:accent1><a:srgbClr val="336699"/></a:accent1>
  </a:clrScheme></a:themeElements>
</a:theme>
"""


def _write_xray_workbook(
    path: Path,
    *,
    monitor: object = "2",
    number_samples: object = "11",
    qoi_lower: object = "",
    qoi_upper: object = "1",
    omit_options: bool = False,
    theme: bytes = _FIXTURE_THEME,
    theme_index: int = 4,
) -> None:
    """Write a small styled workbook with literal Box X-Ray schema values.

    Decimal-comma strings, blank metadata, and one theme fill exercise the public parser's inputs.
    Values and styles live in the same workbook archive that the parser admits and reads. The
    violation color cell uses the Excel theme color ``theme_index``. The default index 4 is
    accent1 of the fixture theme, 336699, which is the RGB triple (0.2, 0.4, 0.6).
    """
    tables = {
        "Design Variables": [
            [
                "Variable Name",
                "Display Name",
                "Description",
                "Unit",
                "Design Space Lower Bound",
                "Design Space Upper Bound",
                "Solution Box Lower Bound",
                "Solution Box Upper Bound",
            ],
            ["x", "", "test", "m", "0", "10", "", "8"],
            ["y", "Y", "", "", "-1", "1", "-0,5", "0,5"],
        ],
        "Constant Parameters": [
            ["Variable Name", "Display Name", "Description", "Unit", "Value"],
            ["p", "P", "constant", "s", "2,5"],
        ],
        "Quantities of Interest": [
            [
                "Variable Name",
                "Display Name",
                "Description",
                "Unit",
                "Critical Lower Value",
                "Critical Upper Value",
                "Text when violated",
                "Color of points where violated",
            ],
            ["q", "Q", "response", "N", qoi_lower, qoi_upper, "too high", None],
        ],
        "Desired Plots": [["Design Variable x-axis", "Design Variable y-axis"], ["x", "y"]],
        "Other Options": [
            ["Description", "Value"],
            ["Number Of Samples Per Plot", number_samples],
            ["Monitor", monitor],
        ],
    }
    workbook = Workbook()
    try:
        workbook.remove(workbook.active)
        for title, rows in tables.items():
            if omit_options and title == "Other Options":
                continue
            sheet = workbook.create_sheet(title)
            for row in rows:
                sheet.append(row)
        workbook["Quantities of Interest"]["H2"].fill = PatternFill(
            fill_type="solid", fgColor=Color(theme=theme_index)
        )
        workbook.loaded_theme = theme
        workbook.save(path)
    finally:
        workbook.close()


class _Deficits:
    """Return good performance together with a physical violation."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Create aligned constant deficit columns."""
        return DesignEvaluation(-np.ones((len(samples), 1)), np.ones((len(samples), 1)))


def _book(
    path: Path,
    *,
    qoi_upper: object = 0.1,
    formula_cell: tuple[str, str] | None = None,
    design_bounds: tuple[float, float, float | None, float | None] | None = None,
) -> None:
    """Create the required five-sheet layout using small literal rows and optional formulas."""
    tables = {
        "Design Variables": [
            [
                "Variable Name",
                "Display Name",
                "Description",
                "Unit",
                "Design Space Lower Bound",
                "Design Space Upper Bound",
                "Solution Box Lower Bound",
                "Solution Box Upper Bound",
            ],
            ["x", "", "", "", 0, 1, 0.2, 0.8],
            ["y", "", "", "", 0, 1, 0.2, 0.8],
        ],
        "Constant Parameters": [
            ["Variable Name", "Display Name", "Description", "Unit", "Value"],
            ["p", "", "", "", 2],
        ],
        "Quantities of Interest": [
            [
                "Variable Name",
                "Display Name",
                "Description",
                "Unit",
                "Critical Lower Value",
                "Critical Upper Value",
                "Text when violated",
                "Color of points where violated",
            ],
            ["q", "", "", "", None, qoi_upper, "", "red"],
        ],
        "Desired Plots": [["Design Variable x-axis", "Design Variable y-axis"], ["x", "y"]],
        "Other Options": [["Description", "Value"], ["Number Of Samples Per Plot", 2]],
    }
    if design_bounds is not None:
        tables["Design Variables"][1][4:] = list(design_bounds)
    workbook = Workbook()
    workbook.remove(workbook.active)
    try:
        for name, rows in tables.items():
            sheet = workbook.create_sheet(name)
            for row in rows:
                sheet.append(row)
        if formula_cell is not None:
            title, coordinate = formula_cell
            workbook[title][coordinate] = "=0.1"
        workbook.save(path)
    finally:
        workbook.close()


def _rewrite(path: Path, transform: Callable[[str, bytes], bytes]) -> None:
    """Rewrite controlled worksheet Extensible Markup Language (XML) while retaining every unrelated
    ZIP member.
    """
    replacement = path.with_name("replacement.xlsx")
    with ZipFile(path) as source, ZipFile(replacement, "w") as destination:
        for member in source.infolist():
            value = source.read(member)
            if member.filename.startswith("xl/worksheets/"):
                value = transform(member.filename, value)
            destination.writestr(member, value)
    replacement.replace(path)


def _mapping(samples: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Return a known measure above the literal 0.1 requirement limit."""
    return np.full((len(samples), 1), 0.25)


def test_excel_parser_reads_the_workbook_schema_and_reuses_objects(tmp_path: Path) -> None:
    """Parse a real styled workbook into existing domain and session objects.

    Decimal strings and theme fills supply domain values directly from the admitted archive.
    Blank bounds use defaults. Successful parsing invalidates the session's stale projections.
    """
    filename = tmp_path / "box.xlsx"
    _write_xray_workbook(filename)
    existing = XRayDomain(_DeficitEvaluator(), _variables(), number_samples_per_plot=2)
    runtime = XRaySession(existing, save_directory=tmp_path)
    runtime.evaluate_projections(rng=np.random.default_rng(1))
    assert runtime.projections

    domain, parsed_runtime = parse_xray_workbook(
        filename.with_suffix(""),
        existing,
        runtime,
    )

    assert domain is existing
    assert parsed_runtime is runtime
    assert_allclose(domain.solution_box.as_array(), [[2.5, -0.5], [8, 0.5]])
    assert [item.display_name for item in domain.variables] == ["x", "Y"]
    assert_allclose([item.value for item in domain.parameters], [2.5])
    (quantity,) = domain.quantities_of_interest
    assert (quantity.lower, quantity.upper) == (-np.inf, 1.0)
    assert_allclose(quantity.violation_color, [0.2, 0.4, 0.6])
    assert domain.number_samples_per_plot == 11
    assert domain.monitor == 2
    assert parsed_runtime.projections == ()
    assert parsed_runtime.save_directory == tmp_path


def test_excel_parser_validates_all_mutable_targets_before_io(tmp_path: Path) -> None:
    """An invalid runtime target preserves public domain configuration and revision."""
    domain = XRayDomain(_DeficitEvaluator(), _variables())
    before = (domain.variables, domain.quantities_of_interest, domain.parameters, domain.revision)
    with pytest.raises(TypeError, match="gui_runtime_state"):
        parse_xray_workbook(tmp_path / "missing.xlsx", domain, object())  # type: ignore[arg-type]
    assert (
        domain.variables,
        domain.quantities_of_interest,
        domain.parameters,
        domain.revision,
    ) == before


@pytest.mark.parametrize("optional", [None, "", "[]"])
def test_blank_optional_workbook_options_restore_defaults(tmp_path: Path, optional: object) -> None:
    """Absent optional monitor/sample cells restore defaults before option validation."""
    filename = tmp_path / "defaults.xlsx"
    _write_xray_workbook(
        filename,
        monitor=optional,
        number_samples=optional,
        qoi_lower="NaN",
        qoi_upper="Infinity",
    )
    domain, _ = parse_xray_workbook(filename)
    assert domain.monitor == 1
    assert domain.number_samples_per_plot is None
    assert np.isneginf(domain.quantities_of_interest[0].lower)
    assert np.isposinf(domain.quantities_of_interest[0].upper)


def test_workbook_validates_the_final_small_workload_once(tmp_path: Path) -> None:
    """Explicit pairs and sample count override expensive intermediate defaults."""
    workbook = Workbook()
    workbook.remove(workbook.active)
    tables = {
        "Design Variables": [
            [
                "Variable Name",
                "Display Name",
                "Description",
                "Unit",
                "Design Space Lower Bound",
                "Design Space Upper Bound",
                "Solution Box Lower Bound",
                "Solution Box Upper Bound",
            ],
            *[[f"x{i}", "", "", "", 0, 1, 0.25, 0.75] for i in range(16)],
        ],
        "Constant Parameters": [["Variable Name", "Display Name", "Description", "Unit", "Value"]],
        "Quantities of Interest": [
            [
                "Variable Name",
                "Display Name",
                "Description",
                "Unit",
                "Critical Lower Value",
                "Critical Upper Value",
                "Text when violated",
                "Color of points where violated",
            ]
        ],
        "Desired Plots": [["Design Variable x-axis", "Design Variable y-axis"], ["x0", "x1"]],
        "Other Options": [["Description", "Value"], ["Number Of Samples Per Plot", 1]],
    }
    for title, rows in tables.items():
        sheet = workbook.create_sheet(title)
        for row in rows:
            sheet.append(row)
    filename = tmp_path / "domain.xlsx"
    try:
        workbook.save(filename)
    finally:
        workbook.close()
    domain, session = parse_xray_workbook(filename, evaluator=_Deficits())
    result = session.evaluate_projections()
    assert result[0].samples.shape == (1, 16)
    assert np.all(result[0].samples >= domain.design_space.lower)
    assert np.all(result[0].samples <= domain.design_space.upper)


def test_workbook_rejects_duplicate_desired_plot_rows(tmp_path: Path) -> None:
    """Workbook pairs follow the same uniqueness contract before a controller renders them."""
    tables = {
        "Design Variables": [
            [
                "Variable Name",
                "Display Name",
                "Description",
                "Unit",
                "Design Space Lower Bound",
                "Design Space Upper Bound",
                "Solution Box Lower Bound",
                "Solution Box Upper Bound",
            ],
            ["x", "", "", "", 0, 1, 0, 1],
            ["y", "", "", "", 0, 1, 0, 1],
        ],
        "Constant Parameters": [["Variable Name", "Display Name", "Description", "Unit", "Value"]],
        "Quantities of Interest": [
            [
                "Variable Name",
                "Display Name",
                "Description",
                "Unit",
                "Critical Lower Value",
                "Critical Upper Value",
                "Text when violated",
                "Color of points where violated",
            ],
            ["q", "", "", "", None, 0.5, "", "red"],
        ],
        "Desired Plots": [
            ["Design Variable x-axis", "Design Variable y-axis"],
            ["x", "y"],
            ["x", "y"],
        ],
        "Other Options": [["Description", "Value"], ["Number Of Samples Per Plot", 2]],
    }
    path = tmp_path / "duplicate.xlsx"
    workbook = Workbook()
    try:
        workbook.remove(workbook.active)
        for title, rows in tables.items():
            worksheet = workbook.create_sheet(title)
            for row in rows:
                worksheet.append(row)
        workbook.save(path)
    finally:
        workbook.close()
    with pytest.raises(ValueError, match="duplicate"):
        parse_xray_workbook(path, evaluator=lambda samples: samples[:, :1])


@pytest.mark.parametrize(
    "lower, upper, supplied_lower, supplied_upper, scale, expected",
    [
        (0.0, 8.0, None, None, 1.0, [2.0, 6.0]),
        (1e308, 1.5e308, None, None, 1e308, [1.125, 1.375]),
        (-1e308, 1e308, None, None, 1e308, [-0.5, 0.5]),
        (1e308, 1.5e308, 1.1e308, 1.4e308, 1e308, [1.1, 1.4]),
        (-1e308, 1e308, -9e307, None, 1e308, [-0.9, 0.5]),
        (-1e308, 1e308, None, 9e307, 1e308, [-0.5, 0.9]),
    ],
)
def test_workbook_default_box_uses_finite_quarter_points(
    tmp_path: Path,
    lower: float,
    upper: float,
    supplied_lower: float | None,
    supplied_upper: float | None,
    scale: float,
    expected: list[float],
) -> None:
    """Blank bounds use the central half; supplied bounds keep their declared values.

    Quarter points are representable even when a midpoint sum or full width overflows.
    Literal scaled expectations come from each interval's one-quarter and three-quarter points.
    """
    path = tmp_path / "bounds.xlsx"
    _book(path, design_bounds=(lower, upper, supplied_lower, supplied_upper))
    domain, _ = parse_xray_workbook(path, evaluator=_mapping)
    variable = domain.variables[0]
    bounds = np.array([variable.box_lower, variable.box_upper])
    assert np.isfinite(bounds).all()
    assert lower <= variable.box_lower <= variable.box_upper <= upper
    np.testing.assert_allclose(bounds / scale, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "location",
    [
        ("Quantities of Interest", "F2"),
        ("Design Variables", "G2"),
        ("Design Variables", "E2"),
        ("Constant Parameters", "E2"),
    ],
)
def test_uncached_numeric_formula_is_rejected_without_silent_blank_defaults(
    tmp_path: Path, location: tuple[str, str]
) -> None:
    """Optional limits and required numerical values all require usable caches."""
    path = tmp_path / "uncached.xlsx"
    _book(path, formula_cell=location)
    with pytest.raises(ValueError, match="uncached formula"):
        parse_xray_workbook(path, evaluator=_mapping)


@pytest.mark.parametrize("upper, expected_good", [(None, True), (0.1, False)])
def test_intentional_blank_limit_remains_unlimited_and_literal_limit_is_enforced(
    tmp_path: Path, upper: object, expected_good: bool
) -> None:
    """Real blank limits retain their meaning as an unlimited bound independently of formulas."""
    path = tmp_path / "literal.xlsx"
    _book(path, qoi_upper=upper)
    domain, session = parse_xray_workbook(path, evaluator=_mapping)
    projection = session.evaluate_projections()[0]
    np.testing.assert_array_equal(projection.is_good, [expected_good, expected_good])
    if upper is None:
        assert np.isposinf(domain.quantities_of_interest[0].upper)


def test_cached_formula_limit_is_read_as_the_numeric_requirement(tmp_path: Path) -> None:
    """A cached formula and its literal equivalent classify the same known measure."""
    path = tmp_path / "cached.xlsx"
    _book(path, qoi_upper="=1/10")

    def cache(name: str, xml: bytes) -> bytes:
        """Supply an Excel-compatible cached value for the controlled formula cell."""
        if name.endswith("sheet3.xml"):
            return re.sub(rb"<f>1/10</f><v(?:\s*/>|></v>)", b"<f>1/10</f><v>0.1</v>", xml)
        return xml

    _rewrite(path, cache)
    domain, session = parse_xray_workbook(path, evaluator=_mapping)
    assert domain.quantities_of_interest[0].upper == pytest.approx(0.1)
    np.testing.assert_array_equal(session.evaluate_projections()[0].is_good, [False, False])


@pytest.mark.parametrize("cache_type, cache_value", [("n", "NaN"), ("e", "#VALUE!")])
def test_unusable_formula_cache_does_not_become_an_unlimited_requirement(
    tmp_path: Path, cache_type: str, cache_value: str
) -> None:
    """Nonempty formula caches must still carry usable numeric requirement evidence."""
    path = tmp_path / "unusable-cache.xlsx"
    _book(path, qoi_upper="=1/10")

    def cache(name: str, xml: bytes) -> bytes:
        """Supply a controlled unusable error or NaN cache for the formula cell."""
        if name.endswith("sheet3.xml"):
            value = (f'<c r="F2" t="{cache_type}"><f>1/10</f><v>{cache_value}</v></c>').encode()
            return re.sub(rb'<c r="F2"[^>]*>.*?</c>', value, xml)
        return xml

    _rewrite(path, cache)
    with pytest.raises(ValueError, match="numeric cache"):
        parse_xray_workbook(path, evaluator=_mapping)


def test_workbook_byte_cap_rejects_before_archive_reading(tmp_path: Path) -> None:
    """Workbook byte admission rejects the controlled input before parsing a ZIP archive."""
    filename = tmp_path / "oversized.xlsx"
    filename.write_bytes(b"more than four bytes")
    with pytest.raises(ValueError, match="bytes"):
        parse_xray_workbook(filename, input_limits=InputLimits(maximum_file_bytes=4))


def test_malformed_workbook_archive_reports_container_rejection(tmp_path: Path) -> None:
    """A non-ZIP workbook input reports the project container diagnostic."""
    malformed = tmp_path / "malformed.xlsx"
    malformed.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="ZIP"):
        parse_xray_workbook(malformed)


def test_declared_sheet_cap_rejects_before_reader_allocation(tmp_path: Path) -> None:
    """Workbook metadata declares three sheets under an explicit two-sheet cap."""
    declared_sheets = tmp_path / "declared-sheet-count-large.xlsx"
    with ZipFile(declared_sheets, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr(
            "xl/workbook.xml",
            """<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
            <sheets><sheet name="a"/><sheet name="b"/><sheet name="c"/></sheets>
            </workbook>""",
        )
        archive.writestr("xl/worksheets/sheet1.xml", "<worksheet/>")
    sheet_domain = XRayDomain(
        _DeficitEvaluator(),
        resource_limits=XRayResourceLimits(maximum_sheets=2),
    )
    with pytest.raises(ValueError, match="sheet"):
        parse_xray_workbook(declared_sheets, sheet_domain)


def test_declared_worksheet_row_cap_rejects_before_reader_allocation(tmp_path: Path) -> None:
    """The declared A1:B11 range exceeds the configured ten-row cap.

    The rewritten archive keeps every other member, so admission reaches the worksheet row cap.
    """
    declared = tmp_path / "declared-large.xlsx"
    _write_xray_workbook(declared)
    with ZipFile(declared) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    members["xl/worksheets/sheet1.xml"] = (
        b'<worksheet><dimension ref="A1:B11"/><sheetData/></worksheet>'
    )
    with ZipFile(declared, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    with pytest.raises(ValueError, match="row"):
        parse_xray_workbook(declared, input_limits=InputLimits(maximum_rows=10))


@pytest.mark.parametrize("dimension", ["missing", "understated"])
def test_real_worksheet_data_survives_missing_or_understated_dimensions(
    tmp_path: Path, dimension: str
) -> None:
    """Extensible Markup Language (XML) coordinates preserve rows and columns that read-only
    metadata underreports.
    """
    path = tmp_path / "dimensions.xlsx"
    _book(path)

    def change(name: str, xml: bytes) -> bytes:
        """Remove or reduce each worksheet's dimension declaration."""
        value = b"" if dimension == "missing" else b'<dimension ref="A1"/>'
        return re.sub(rb"<dimension[^>]*/>", value, xml)

    _rewrite(path, change)
    domain, session = parse_xray_workbook(path, evaluator=_mapping)
    np.testing.assert_allclose(domain.design_space.as_array(), [[0, 0], [1, 1]], atol=1e-12)
    np.testing.assert_array_equal(session.evaluate_projections()[0].is_good, [False, False])
    limited = XRayDomain()
    with pytest.raises(ValueError, match="maximum_rows"):
        parse_xray_workbook(
            path, limited, evaluator=_mapping, input_limits=InputLimits(maximum_rows=2)
        )
    assert not limited.variables


def test_sparse_far_coordinate_is_rejected_before_reader_expansion(tmp_path: Path) -> None:
    """Actual Extensible Markup Language (XML) coordinates cannot evade a column cap with a small
    declaration.
    """
    path = tmp_path / "sparse.xlsx"
    _book(path)

    def sparse(name: str, xml: bytes) -> bytes:
        """Place one controlled cell outside the bounded reader's admitted extent."""
        if name.endswith("sheet3.xml"):
            return xml.replace(
                b"</sheetData>", b'<row r="3"><c r="XFD3" t="n"><v>1</v></c></row></sheetData>'
            )
        return xml

    _rewrite(path, sparse)
    with pytest.raises(ValueError, match="maximum_columns"):
        parse_xray_workbook(path, evaluator=_mapping, input_limits=InputLimits(maximum_columns=20))


def test_worksheet_cell_cap_rejects_a_larger_sheet_before_any_domain_change(
    tmp_path: Path,
) -> None:
    """A three-cell cap rejects the controlled workbook, whose first sheet has more cells."""
    path = tmp_path / "cells.xlsx"
    _book(path)
    limited = XRayDomain()
    with pytest.raises(ValueError, match="maximum_cells"):
        parse_xray_workbook(
            path, limited, evaluator=_mapping, input_limits=InputLimits(maximum_cells=3)
        )
    assert not limited.variables


def test_declared_theme_byte_cap_rejects_before_reader_allocation(tmp_path: Path) -> None:
    """Archive metadata rejects a nine-byte theme under an eight-byte cap."""
    declared_theme = tmp_path / "declared-theme-large.xlsx"
    with ZipFile(declared_theme, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("xl/theme/theme1.xml", "123456789")
    theme_domain = XRayDomain(
        _DeficitEvaluator(),
        resource_limits=XRayResourceLimits(maximum_theme_bytes=8),
    )
    with pytest.raises(ValueError, match="theme"):
        parse_xray_workbook(declared_theme, theme_domain)


def test_unsafe_theme_declarations_produce_no_color_evidence(tmp_path: Path) -> None:
    """A theme with an entity declaration supplies no theme color, so the default red remains.

    Defensive Extensible Markup Language (XML) parsing rejects entity-bearing theme content.
    The violation cell's theme fill then has no resolved color.
    """
    filename = tmp_path / "unsafe-theme.xlsx"
    _write_xray_workbook(filename, theme=b"<!DOCTYPE theme [<!ENTITY x 'x'>]><theme>&x;</theme>")
    domain, _ = parse_xray_workbook(filename)
    assert_allclose(domain.quantities_of_interest[0].violation_color, [1.0, 0.0, 0.0])


@pytest.mark.parametrize(
    ("theme_index", "theme", "expected"),
    [
        (0, _FIXTURE_THEME, [1.0, 1.0, 1.0]),
        (4, _FIXTURE_THEME.replace(b'val="EEEEEE"', b'val="broken"'), [0.2, 0.4, 0.6]),
    ],
    ids=["index-0-is-light-1", "invalid-entry-keeps-its-position"],
)
def test_theme_fill_resolves_the_excel_theme_color_index(
    tmp_path: Path, theme_index: int, theme: bytes, expected: list[float]
) -> None:
    """Excel theme color 0 is light 1 (FFFFFF), not the first scheme entry dark 1 (000000).

    The scheme lists dk1, lt1, dk2, lt2, then the accents; Excel numbers lt1, dk1, lt2, dk2,
    then the accents. An lt2 entry without a valid color must not shift accent1 (index 4).
    """
    filename = tmp_path / "theme-index.xlsx"
    _write_xray_workbook(filename, theme=theme, theme_index=theme_index)
    domain, _ = parse_xray_workbook(filename)
    assert_allclose(domain.quantities_of_interest[0].violation_color, expected, atol=1e-12)


@pytest.mark.parametrize("omit_options", [False, True])
def test_workbook_reader_releases_the_file_after_success_or_missing_sheet(
    tmp_path: Path, omit_options: bool
) -> None:
    """Parsing releases the workbook file after reading it or after rejecting a missing sheet.

    On Windows, an open archive handle blocks deletion. Deleting the file therefore detects a
    reader that the parser did not close.
    """
    filename = tmp_path / "reader-close.xlsx"
    _write_xray_workbook(filename, omit_options=omit_options)
    if omit_options:
        with pytest.raises(ValueError, match="missing sheets"):
            parse_xray_workbook(filename)
    else:
        parse_xray_workbook(filename)
    filename.unlink()
    assert not filename.exists()
