"""Test Box X-Ray workbook behavior.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.sso import (
    DesignEvaluation,
    DesignParameter,
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRayResourceLimits,
    XRaySession,
    parse_xray_workbook,
)
from designopt.sso.xray import _theme_colors, _worksheet_rows


class _DeficitEvaluator:
    """Evaluate a quadratic performance requirement with no physical constraints."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        performance = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(performance, np.empty((samples.shape[0], 0)))


class _Workbook:
    """Supply controlled workbook values, styles, themes, and observable close state.

    The separate ZIP fixture controls archive admission. These reader records control parsed data.
    """

    def __init__(self) -> None:
        self._sheets = {
            "Design Variables": _Sheet(
                [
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
                ]
            ),
            "Constant Parameters": _Sheet(
                [
                    ["Variable Name", "Display Name", "Description", "Unit", "Value"],
                    ["p", "P", "constant", "s", "2,5"],
                ]
            ),
            "Quantities of Interest": _Sheet(
                [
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
                    ["q", "Q", "response", "N", "", "1", "too high", None],
                ]
            ),
            "Desired Plots": _Sheet(
                [
                    ["Design Variable x-axis", "Design Variable y-axis"],
                    ["x", "y"],
                ]
            ),
            "Other Options": _Sheet(
                [
                    ["Description", "Value"],
                    ["Number Of Samples Per Plot", "11"],
                    ["Monitor", "2"],
                ]
            ),
        }
        self.sheetnames = list(self._sheets)
        self.closed = False
        color_cell = self._sheets["Quantities of Interest"]._rows[1][7]
        color_cell.fill.fill_type = "solid"
        color_cell.fill.fgColor.type = "theme"
        color_cell.fill.fgColor.theme = 4
        self.loaded_theme = b"""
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

    def __getitem__(self, name: str) -> _Sheet:
        return self._sheets[name]

    def close(self) -> None:
        self.closed = True


def _variables() -> tuple[DesignVariable, ...]:
    """Return two bounded design variables with distinct display metadata."""
    return (
        DesignVariable("x", 0, 10, 2, 8, description="first", unit="m"),
        DesignVariable("y", -1, 1, -0.5, 0.5, display_name="Y"),
    )


class _Sheet:
    """Expose manually supplied rows as styled cells for the controlled workbook reader."""

    def __init__(self, values: list[list[object]]) -> None:
        self._rows = tuple(tuple(_Cell(value) for value in row) for row in values)

    def iter_rows(self, **options: object) -> tuple[tuple[_Cell, ...], ...]:
        return self._rows


def _write_mock_reader_xlsx(path: Path) -> None:
    """Write a small real ZIP archive for preflight metadata and worksheet admission.

    Empty worksheet payloads keep the archive small. The supplied reader separately provides
    values and styles through _Workbook records, so archive admission and parsing stay controlled.
    """
    titles = (
        "Design Variables",
        "Constant Parameters",
        "Quantities of Interest",
        "Desired Plots",
        "Other Options",
    )
    sheets = "".join(
        f'<sheet name="{title}" sheetId="{index}" r:id="rId{index}"/>'
        for index, title in enumerate(titles, 1)
    )
    relationships = "".join(
        f'<Relationship Id="rId{index}" Target="/xl/worksheets/sheet{index}.xml"/>'
        for index in range(1, 6)
    )
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr(
            "xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
            + sheets
            + "</sheets></workbook>",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + relationships
            + "</Relationships>",
        )
        for index in range(1, 6):
            archive.writestr(
                f"xl/worksheets/sheet{index}.xml", "<worksheet><sheetData/></worksheet>"
            )


class _Cell:
    """Hold one parsed value and mutable fill style for controlled workbook input."""

    def __init__(self, value: object) -> None:
        self.value = value
        color = SimpleNamespace(type=None, rgb=None, indexed=None, theme=None, tint=0.0)
        self.fill = SimpleNamespace(fill_type=None, fgColor=color)


def _mutable_domain() -> XRayDomain:
    """Build independent variables, requirements and parameters for changes tests."""
    return XRayDomain(
        lambda samples, *parameters: np.zeros((len(samples), 2)),
        _variables(),
        (
            QuantityOfInterest("q1", -1, 1, violation_text="q1 bad"),
            QuantityOfInterest("q2", -2, 2, violation_color=(0, 0, 1)),
        ),
        (DesignParameter("p", 3, description="constant", unit="s"),),
    )


def test_domain_bounds_updates_are_atomic_and_preserve_variable_metadata() -> None:
    """Bound setters retain their selected coordinate and reject an invalid box atomically."""
    domain = _mutable_domain()
    assert domain.get_plot_desired_pairs() == ((0, 1),)
    assert domain.get_design_variable_display_names() == ("x", "Y")
    assert_allclose(domain.get_design_box(), [[2, -0.5], [8, 0.5]])

    domain.update_design_box_lower_bounds([3, -0.25])
    domain.update_design_box_upper_bounds(0.75, 1)
    domain.update_design_space_lower_bounds(-2, 1)
    domain.update_design_space_upper_bounds(2, 1)
    assert_allclose(domain.get_design_box(), [[3, -0.25], [8, 0.75]])
    assert_allclose(domain.get_design_space(), [[0, -2], [10, 2]])
    before = domain.get_design_box().copy()
    with pytest.raises(ValueError):
        domain.update_design_box_lower_bounds([9, 2])
    assert_allclose(domain.get_design_box(), before)


def test_domain_requirement_updates_preserve_limits_activation_and_colors() -> None:
    """Requirement setters select one quantity and disable only its effective bounds."""
    domain = _mutable_domain()
    domain.update_quantities_of_interest_lower_limits(-4, 1)
    domain.update_quantities_of_interest_upper_limits(6, 1)
    domain.update_quantities_of_interest_active_status(False, 1)
    domain.update_quantities_of_interest_color_when_violated((0.1, 0.2, 0.3), 1)
    assert_allclose(domain.get_quantities_of_interest_limits(1), [[-4], [6]])
    np.testing.assert_array_equal(domain.get_quantities_of_interest_active_status(), [True, False])
    assert_allclose(domain.get_quantities_of_interest_colors_when_violated(1), [[0.1, 0.2, 0.3]])
    assert np.isneginf(domain.active_qoi_limits[0, 1])
    assert np.isposinf(domain.active_qoi_limits[1, 1])


def test_domain_parameter_updates_preserve_parameter_metadata() -> None:
    """A parameter value changes without losing its name or authored description."""
    domain = _mutable_domain()
    assert domain.get_design_parameters_names() == ("p",)
    assert domain.get_design_parameters_comment() == ("constant",)
    domain.update_design_parameters(4, 0)
    assert_allclose(domain.get_design_parameters(), [4])


def test_domain_option_aliases_normalize_configuration() -> None:
    """CamelCase names and name/value lists reach the corresponding options."""
    domain = _mutable_domain()
    domain.update_points_per_figure(25)
    domain.configure(
        {
            "PlotOptionsGood": [["MarkerSize", 12], ["Alpha", 0.5]],
            "SamplingOptions": ["Candidate Fraction", 0.25],
            "OptimizationOptions": [["MaximumIterations", 3]],
        }
    )
    assert domain.number_samples_per_plot == 25
    assert domain.plot_options_good == {"s": 12, "alpha": 0.5}
    assert domain.sampling_options == {"candidate_fraction": 0.25}
    assert domain.optimization_options == {"MaximumIterations": 3}


def test_raw_function_mapping_receives_parameters_and_active_qoi_limits() -> None:
    calls: list[np.ndarray] = []

    def mapping(samples: np.ndarray, parameters: np.ndarray) -> np.ndarray:
        calls.append(parameters.copy())
        return (samples[:, 0] + parameters[0])[:, None]

    domain = XRayDomain(
        mapping,
        _variables(),
        (QuantityOfInterest("response", upper=4),),
        (DesignParameter("offset", 2),),
    )
    evaluation = domain.effective_evaluator().evaluate(np.array([[1.0, 0.0], [3.0, 0.0]]))
    assert_allclose(evaluation.performance_deficit[:, 0], [-0.25, 0.25])
    assert_allclose(calls[0], [2])

    domain.update_quantities_of_interest_active_status(False)
    disabled = domain.effective_evaluator().evaluate(np.array([[100.0, 0.0]]))
    assert disabled.performance_deficit[0, 0] <= 0


def test_session_honors_sampling_method_options_and_resets_runtime() -> None:
    calls: list[tuple[int, float]] = []

    def midpoint_sampler(
        box: object,
        count: int,
        _rng: np.random.Generator,
        *,
        fraction: float,
    ) -> np.ndarray:
        bounds = box
        calls.append((count, fraction))
        return np.repeat(
            (bounds.lower + fraction * bounds.lengths).reshape(1, -1),
            count,
            axis=0,
        )

    domain = XRayDomain(
        _DeficitEvaluator(),
        _variables(),
        sampling_method=midpoint_sampler,
        sampling_options={"fraction": 0.25},
        number_samples_per_plot=12,
    )
    session = XRaySession(domain, save_directory=Path("preferred"))
    projections = session.evaluate_projections(rng=np.random.default_rng(1))
    assert projections[0].samples.shape == (12, 2)
    assert sum(count for count, _ in calls) == 12
    np.testing.assert_allclose([fraction for _, fraction in calls], 0.25, atol=1e-12)
    assert_allclose(projections[0].samples, np.tile([2.5, -0.5], (12, 1)))
    session.selected_values = np.ones(2)
    session.reset_for_new_domain()
    assert session.save_directory == Path("preferred")
    assert session.projections == ()
    assert session.selected_values is None


def test_excel_parser_reads_the_workbook_schema_and_reuses_objects(tmp_path: Path) -> None:
    """Parse styled cell values into existing domain/session objects and close the supplied reader.

    Archive metadata admits the real ZIP container. Controlled reader records then test decimal
    parsing, theme colors, missing-bound defaults, and stale projection invalidation.
    """
    workbook = _Workbook()
    module = ModuleType("openpyxl")
    module.load_workbook = lambda *_args, **_kwargs: workbook  # type: ignore[attr-defined]
    filename = tmp_path / "box.xlsx"
    _write_mock_reader_xlsx(filename)
    existing = XRayDomain(_DeficitEvaluator())
    runtime = XRaySession(existing, save_directory=tmp_path)
    runtime.projections = cast_projection_sentinel = (object(),)

    with patch.dict(sys.modules, {"openpyxl": module}):
        domain, parsed_runtime = parse_xray_workbook(
            filename.with_suffix(""),
            existing,
            runtime,
        )

    assert domain is existing
    assert parsed_runtime is runtime
    assert workbook.closed
    assert_allclose(domain.get_design_box(), [[2.5, -0.5], [8, 0.5]])
    assert domain.get_design_variable_display_names() == ("x", "Y")
    assert_allclose(domain.get_design_parameters(), [2.5])
    assert_allclose(domain.get_quantities_of_interest_limits(), [[-np.inf], [1]])
    assert_allclose(domain.get_quantities_of_interest_colors_when_violated(), [[0.2, 0.4, 0.6]])
    assert domain.number_samples_per_plot == 11
    assert domain.monitor == 2
    assert parsed_runtime.projections == ()
    assert parsed_runtime.save_directory == tmp_path
    assert cast_projection_sentinel != parsed_runtime.projections


def test_excel_parser_validates_all_mutable_targets_before_io(tmp_path: Path) -> None:
    """An invalid runtime target preserves public domain configuration and revision."""
    domain = XRayDomain(_DeficitEvaluator(), _variables())
    before = (domain.variables, domain.quantities_of_interest, domain.parameters, domain.revision)
    box = domain.get_design_box().copy()
    space = domain.get_design_space().copy()
    with pytest.raises(TypeError, match="gui_runtime_state"):
        parse_xray_workbook(tmp_path / "missing.xlsx", domain, object())  # type: ignore[arg-type]
    assert (
        domain.variables,
        domain.quantities_of_interest,
        domain.parameters,
        domain.revision,
    ) == before
    assert_allclose(domain.get_design_box(), box)
    assert_allclose(domain.get_design_space(), space)


def test_workbook_byte_cap_rejects_before_archive_reading(tmp_path: Path) -> None:
    """Workbook byte admission rejects the controlled input before parsing a ZIP archive."""
    filename = tmp_path / "oversized.xlsx"
    filename.write_bytes(b"more than four bytes")
    limits = XRayResourceLimits(maximum_workbook_bytes=4)
    domain = XRayDomain(_DeficitEvaluator(), resource_limits=limits)
    with pytest.raises(ValueError, match="bytes"):
        parse_xray_workbook(filename, domain)


def test_worksheet_row_cap_rejects_before_cell_iteration() -> None:
    """A declared eleventh row exceeds the ten-row reader cap."""
    sheet = SimpleNamespace(max_row=11, max_column=2, iter_rows=lambda: iter(()))
    row_limits = XRayResourceLimits(maximum_worksheet_rows=10)
    with pytest.raises(ValueError, match="row"):
        _worksheet_rows(sheet, limits=row_limits)


def test_theme_byte_cap_rejects_before_xml_parsing() -> None:
    """The controlled theme text exceeds its eight-byte parsing cap."""
    with pytest.raises(ValueError, match="theme"):
        _theme_colors(b"<theme/>" * 4, maximum_bytes=8)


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
    """The declared A1:B11 range exceeds the configured ten-row cap."""
    declared = tmp_path / "declared-large.xlsx"
    _write_mock_reader_xlsx(declared)
    with ZipFile(declared) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    members["xl/worksheets/sheet1.xml"] = (
        b'<worksheet><dimension ref="A1:B11"/><sheetData/></worksheet>'
    )
    # Retain valid workbook relationships so admission reaches the worksheet row cap.
    with ZipFile(declared, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    limited_domain = XRayDomain(
        _DeficitEvaluator(),
        resource_limits=XRayResourceLimits(maximum_worksheet_rows=10),
    )
    with pytest.raises(ValueError, match="row"):
        parse_xray_workbook(declared, limited_domain)


def test_malformed_workbook_archive_reports_container_rejection(tmp_path: Path) -> None:
    """A non-ZIP workbook input reports the project container diagnostic."""
    malformed = tmp_path / "malformed.xlsx"
    malformed.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="ZIP"):
        parse_xray_workbook(malformed)


def test_unsafe_theme_declarations_produce_no_color_evidence() -> None:
    """A document type with an entity declaration supplies no trusted theme colors.

    Defensive Extensible Markup Language (XML) parsing rejects entity-bearing theme content.
    """
    assert _theme_colors(b"<!DOCTYPE theme [<!ENTITY x 'x'>]><theme>&x;</theme>") == ()


@pytest.mark.parametrize("optional", [None, "", "[]"])
def test_blank_optional_workbook_options_restore_defaults(tmp_path: Path, optional: object) -> None:
    """Absent optional monitor/sample cells restore defaults before option validation."""
    workbook = _Workbook()
    workbook._sheets["Other Options"] = _Sheet(
        [
            ["Description", "Value"],
            ["Monitor", optional],
            ["Number Of Samples Per Plot", optional],
        ]
    )
    workbook._sheets["Quantities of Interest"]._rows[1][4].value = "NaN"
    workbook._sheets["Quantities of Interest"]._rows[1][5].value = "Infinity"
    module = ModuleType("openpyxl")
    module.load_workbook = lambda *_args, **_kwargs: workbook
    filename = tmp_path / "defaults.xlsx"
    _write_mock_reader_xlsx(filename)
    with patch.dict(sys.modules, {"openpyxl": module}):
        domain, _ = parse_xray_workbook(filename)
    assert domain.monitor == 1
    assert domain.number_samples_per_plot is None
    assert np.isneginf(domain.quantities_of_interest[0].lower)
    assert np.isposinf(domain.quantities_of_interest[0].upper)
