"""Test formula caches, actual worksheet dimensions, and bounded Excel workbook (XLSX) reading.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from openpyxl import Workbook

from designopt.sso import XRayDomain, XRayResourceLimits, parse_xray_workbook
from designopt.sso._xray_workbook import _reader_limits, _worksheet_rows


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
    np.testing.assert_allclose(domain.get_design_space(), [[0, 0], [1, 1]], atol=1e-12)
    np.testing.assert_array_equal(session.evaluate_projections()[0].is_good, [False, False])
    limited = XRayDomain(resource_limits=XRayResourceLimits(maximum_worksheet_rows=2))
    with pytest.raises(ValueError, match="maximum_rows"):
        parse_xray_workbook(path, limited, evaluator=_mapping)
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
    limited = XRayDomain(resource_limits=XRayResourceLimits(maximum_worksheet_columns=20))
    with pytest.raises(ValueError, match="maximum_columns"):
        parse_xray_workbook(path, limited, evaluator=_mapping)


def test_unknown_dimension_producer_stops_at_cell_cap_before_later_failure() -> None:
    """A bounded iterator rejects the first unfunded row before asking for another."""

    class Rows:
        """Supply unknown dimensions and a producer failure after the admitted boundary."""

        def iter_rows(self, **options: object) -> object:
            """Yield two small rows; advancing beyond them is an observable error."""
            yield (SimpleNamespace(value="Value"), SimpleNamespace(value="Description"))
            yield (SimpleNamespace(value=2), SimpleNamespace(value="x"))
            raise AssertionError("producer advanced beyond cell admission")

    limits = XRayResourceLimits(maximum_worksheet_cells=3)
    with pytest.raises(ValueError, match="maximum_cells"):
        _worksheet_rows(Rows(), limits=limits)


def test_reader_policy_adapter_preserves_controlled_resource_values() -> None:
    """Wrapper policy adaptation preserves actual reader admission behavior."""
    limits = XRayResourceLimits(
        maximum_worksheet_rows=1, maximum_worksheet_columns=2, maximum_worksheet_cells=2
    )
    policy = _reader_limits(limits)
    from designopt.core.io import iter_bounded_worksheet_rows

    class Rows:
        """Return two literal rows for a one-row scoped policy."""

        def iter_rows(self, **options: object) -> object:
            """Expose an ordinary two-row value stream."""
            return iter(((1, 2), (3, 4)))

    with pytest.raises(ValueError, match="maximum_rows"):
        tuple(iter_bounded_worksheet_rows(Rows(), limits=policy))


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
