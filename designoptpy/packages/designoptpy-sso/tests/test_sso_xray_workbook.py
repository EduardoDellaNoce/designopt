# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the Box X-Ray workbook reader.

The reader parses a five-sheet Excel workbook (XLSX) or OpenDocument spreadsheet (``.ods``)
into a domain and a session. It validates
the complete workbook before it changes supplied objects. Resource limits reject oversized
archives, sheets, and themes before the reader allocates their contents.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
from numpy.testing import assert_allclose
from opendocument_fixtures import NAMESPACES, content_text, write_opendocument
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Color, PatternFill

from designoptpy.core import DesignEvaluation, InputLimits
from designoptpy.sso.models import StoredProjectionEvaluation
from designoptpy.sso.xray import (
    DesignVariable,
    XRayDomain,
    XRayResourceLimits,
    XRaySampleData,
    XRaySession,
    parse_xray_workbook,
)


def test_workbook_stored_rows_follow_names_and_direct_physical_columns(tmp_path: Path) -> None:
    """Protect named stored columns, explicit infinity rejection, and physical measures.

    ``tmp_path`` owns the workbook. No return value. Stored columns deliberately differ
    from record order, so a positional importer would silently attach wrong responses.
    """
    path = tmp_path / "stored.xlsx"
    _write_xray_workbook(path)
    workbook = load_workbook(path)
    try:
        sheet = workbook.create_sheet("Stored Samples")
        sheet.append(["q", "y", "physical", "x"])
        sheet.append(["+Inf", 0.1, -1, 3])
        sheet.append([0.5, 0.2, 1, 4])
        workbook["Other Options"].append(["physical_feasibility_columns", "'physical'"])
        workbook.save(path)
    finally:
        workbook.close()
    domain, _ = parse_xray_workbook(path)
    assert domain.evaluator is None
    assert domain.sample_data is not None
    assert_allclose(domain.sample_data.design_samples, [[3, 0.1], [4, 0.2]])
    assert_allclose(domain.sample_data.physical_measures, [[-1], [1]])
    assert np.isposinf(domain.sample_data.performance_measures[0, 0])


def test_stored_override_ignores_invalid_sheet_and_its_physical_option(tmp_path: Path) -> None:
    """Protect explicit stored replacements from malformed workbook-only source settings.

    ``tmp_path`` owns the workbook. No return value. Ignored rows cannot block replacement.
    """
    path = tmp_path / "replaced.xlsx"
    _write_xray_workbook(path)
    workbook = load_workbook(path)
    try:
        workbook.create_sheet("Stored Samples").append(["unusable"])
        workbook["Other Options"].append(["physical_feasibility_columns", "{broken"])
        workbook.save(path)
    finally:
        workbook.close()
    replacement = XRaySampleData(np.array([[3.0, 0.1]]), np.array([[0.5]]))
    domain, _ = parse_xray_workbook(path, sample_data=replacement)
    assert domain.sample_data is not None
    assert_allclose(domain.sample_data.design_samples, replacement.design_samples)


def test_stored_override_ignores_the_size_of_the_replaced_sheet(tmp_path: Path) -> None:
    """Protect explicit stored replacements from the size limit of the replaced sheet.

    ``tmp_path`` owns the workbook. No return value. The same sheet still counts when it is read.
    """
    path = tmp_path / "large_sheet.xlsx"
    _write_xray_workbook(path)
    workbook = load_workbook(path)
    try:
        sheet = workbook.create_sheet("Stored Samples")
        sheet.append(["x1", "x2", "q1"])
        for row in range(30):
            sheet.append([1.0, 0.1, float(row)])
        workbook.save(path)
    finally:
        workbook.close()
    limits = InputLimits(maximum_rows=20)
    replacement = XRaySampleData(np.array([[3.0, 0.1]]), np.array([[0.5]]))
    domain, _ = parse_xray_workbook(path, sample_data=replacement, input_limits=limits)
    assert domain.sample_data is not None
    assert domain.sample_data.number_rows == 1
    with pytest.raises(ValueError, match="maximum_rows"):
        parse_xray_workbook(path, input_limits=limits)


@pytest.mark.parametrize("value", [None, "{broken", "12"])
def test_physical_stored_option_names_its_error_or_accepts_blank(
    tmp_path: Path, value: str | None
) -> None:
    """Protect blank-default and malformed physical-column import decisions.

    ``tmp_path`` owns the workbook; ``value`` is one option-cell fixture. No return value.
    Blank means no physical columns; malformed or numeric values identify that option.
    """
    path = tmp_path / "physical.xlsx"
    _write_xray_workbook(path)
    workbook = load_workbook(path)
    try:
        workbook["Other Options"].append(["physical_feasibility_columns", value])
        workbook.save(path)
    finally:
        workbook.close()
    if value is None:
        domain, _ = parse_xray_workbook(path)
        assert domain.sample_data is None
    else:
        with pytest.raises(ValueError, match="physical_feasibility_columns"):
            parse_xray_workbook(path)


def test_workbook_model_and_stored_rows_reject_without_changing_domain(tmp_path: Path) -> None:
    """Protect model/data source exclusivity before workbook import mutates live records.

    ``tmp_path`` owns the workbook. No return value. The original domain and its revision
    remain intact when the workbook attempts to add stored rows to a model configuration.
    """
    path = tmp_path / "mixed.xlsx"
    _write_xray_workbook(path)
    workbook = load_workbook(path)
    try:
        sheet = workbook.create_sheet("Stored Samples")
        sheet.append(["x", "y", "q"])
        sheet.append([3, 0.1, 0.5])
        workbook.save(path)
    finally:
        workbook.close()
    domain = XRayDomain(evaluator=_DeficitEvaluator(), variables=_variables())
    revision = domain.revision
    with pytest.raises(ValueError, match="model or stored"):
        parse_xray_workbook(path, domain)
    assert domain.revision == revision
    assert domain.quantities_of_interest == ()


class _DeficitEvaluator:
    """Evaluate a quadratic performance requirement with no physical constraints."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return the squared-radius deficit sum(samples**2) - 0.5 and no physical requirements.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column sum(samples**2, axis=1) - 0.5 and an empty physical matrix.
            Both have one row per design.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        performance = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(performance, np.empty((samples.shape[0], 0)))


def _variables() -> tuple[DesignVariable, ...]:
    """Return two bounded design variables with distinct display metadata.

    No call-time inputs.

    No parameters.

    Returns
    -------
    tuple
        Two design-variable records, x and y, with the declared bounds and distinct display
        metadata.
    """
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
    monitor: str | int | None = "2",
    number_samples: str | int | None = "11",
    qoi_lower: str | float | None = "",
    qoi_upper: str | float | None = "1",
    omit_options: bool = False,
    theme: bytes = _FIXTURE_THEME,
    theme_index: int = 4,
) -> None:
    """Write a small styled workbook with literal Box X-Ray schema values.

    Parameters
    ----------
    path : Path
        Temporary workbook path to create or rewrite.
    monitor : str | int | None, optional, default='2'
        Literal optional monitor cell value; blank values request the parser default.
    number_samples : str | int | None, optional, default='11'
        Nonnegative requested sample count, or a literal cell value in workbook fixtures.
    qoi_lower : str | float | None, optional, default=''
        Literal lower quantity-of-interest limit. A blank value leaves the bound inactive.
    qoi_upper : str | float | None, optional, default='1'
        Literal upper quantity-of-interest limit. A blank value leaves the bound inactive.
    omit_options : bool, optional, default=False
        Whether to omit the required Other Options sheet and exercise missing-sheet
        handling.
    theme : bytes, optional, default=_FIXTURE_THEME
        Office theme XML bytes embedded in the workbook fixture.
    theme_index : int, optional, default=4
        Nonnegative Excel theme color index used by the violation-cell fill.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Decimal-comma strings, blank metadata, and one theme fill exercise the public parser's
    inputs. Values and styles live in the same workbook archive that the parser admits and
    reads. The violation color cell uses the Excel theme color ``theme_index``. The default
    index 4 is accent1 of the fixture theme, 336699, which is the RGB triple (0.2, 0.4,
    0.6).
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
            ["number_samples_per_plot", number_samples],
            ["monitor", monitor],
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
        """Create aligned constant deficit columns.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column equal to -1 and one physical column equal to +1, with one row
            per design.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        return DesignEvaluation(-np.ones((len(samples), 1)), np.ones((len(samples), 1)))


def _book(
    path: Path,
    *,
    qoi_upper: str | float | None = 0.1,
    formula_cell: tuple[str, str] | None = None,
    design_bounds: tuple[float, float, float | None, float | None] | None = None,
) -> None:
    """Create the required five-sheet layout using small literal rows and optional formulas.

    Parameters
    ----------
    path : Path
        Temporary workbook path to create or rewrite.
    qoi_upper : str | float | None, optional, default=0.1
        Literal upper quantity-of-interest limit. A blank value leaves the bound inactive.
    formula_cell : tuple, optional, default=None
        Optional sheet name and cell coordinate that receive a formula without a cached
        result.
    design_bounds : tuple, optional, default=None
        Optional domain lower/upper bounds and solution-box lower/upper values; None leaves
        fixture defaults.

    Returns
    -------
    None
        No return value.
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
        "Other Options": [["Description", "Value"], ["number_samples_per_plot", 2]],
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
    """Rewrite controlled worksheet Extensible Markup Language (XML) while retaining every
    unrelated ZIP member.

    Parameters
    ----------
    path : Path
        Temporary workbook path to create or rewrite.
    transform : callable
        Worksheet transform called with an archive member name and its XML bytes.

    Returns
    -------
    None
        No return value.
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
    """Return a known measure above the literal 0.1 requirement limit.

    Parameters
    ----------
    samples : numpy.ndarray
        Finite real design matrix with one design per row.
    parameters : numpy.ndarray
        Real constant-parameter array accepted by the mapping interface. Unused by this
        callback.

    Returns
    -------
    numpy.ndarray
        One response column equal to 0.25 for every design, above the literal upper limit
        0.1.
    """
    return np.full((len(samples), 1), 0.25)


def test_excel_parser_reads_the_workbook_schema_and_reuses_objects(tmp_path: Path) -> None:
    """Parse a real styled workbook into existing domain and session objects.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents parsing from replacing supplied objects or retaining stale projections.

    Decimal strings and theme fills supply domain values directly from the admitted archive.
    Blank bounds use defaults. Successful parsing invalidates the session's stale
    projections.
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


@pytest.mark.parametrize(
    "name", ["Number Of Samples Per Plot", "NumberOfSamplesPerPlot", " monitor", "evaluator"]
)
@pytest.mark.parametrize("value", ["2", None])
def test_workbook_option_names_are_exact_file_option_names(
    tmp_path: Path, name: str, value: str | None
) -> None:
    """An Other Options name that is not an exact file option fails, blank value or not.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbook.
    name : str
        Option name that is not a file option: a spaced or CamelCase spelling, a name with
        surrounding white space, or the code-only field ``evaluator``.
    value : str | None
        Option value; None is a blank cell.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a misspelled option row from being ignored or silently translated.
    """
    path = tmp_path / "names.xlsx"
    _write_xray_workbook(path)
    workbook = load_workbook(path)
    try:
        workbook["Other Options"].append([name, value])
        workbook.save(path)
    finally:
        workbook.close()
    with pytest.raises(ValueError, match="workbook option"):
        parse_xray_workbook(path)


def test_workbook_ignores_an_option_row_whose_name_is_white_space(tmp_path: Path) -> None:
    """An Other Options row with a white-space name is a blank row, as an empty name is.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbook.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a visually empty option row from failing as an unknown name.
    """
    path = tmp_path / "blank-name.xlsx"
    _write_xray_workbook(path)
    workbook = load_workbook(path)
    try:
        workbook["Other Options"].append(["   ", "5"])
        workbook.save(path)
    finally:
        workbook.close()
    domain, _ = parse_xray_workbook(path)
    assert domain.number_samples_per_plot == 11


def test_blank_and_empty_matrix_options_keep_the_supplied_domain_values(tmp_path: Path) -> None:
    """A blank option or ``[]`` keeps the supplied domain value, and ``''`` stays text.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbooks.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents a blank ``monitor`` cell and an ``optimization_options`` cell with
    ``[]`` from replacing the values of ``domain_configuration`` with the field defaults.
    Also prevents the quoted empty text ``''`` from being read as a blank cell, which would
    skip option validation.
    """
    first = tmp_path / "first.xlsx"
    _write_xray_workbook(first)
    domain, _ = parse_xray_workbook(first)
    domain.configure(monitor=3, optimization_options={"maximum_iterations": 3})
    second = tmp_path / "second.xlsx"
    _write_xray_workbook(second, monitor=None)
    workbook = load_workbook(second)
    try:
        workbook["Other Options"].append(["optimization_options", "[]"])
        workbook.save(second)
    finally:
        workbook.close()
    parsed, _ = parse_xray_workbook(second, domain_configuration=domain)
    assert parsed.monitor == 3
    assert dict(cast(Mapping[str, object], parsed.optimization_options)) == {
        "maximum_iterations": 3
    }

    quoted = tmp_path / "quoted.xlsx"
    _write_xray_workbook(quoted)
    workbook = load_workbook(quoted)
    try:
        workbook["Other Options"].append(["marker_colors_criterion", "''"])
        workbook.save(quoted)
    finally:
        workbook.close()
    with pytest.raises(ValueError, match="marker_colors_criterion"):
        parse_xray_workbook(quoted)


def test_workbook_sampling_option_whole_numbers_reach_the_sampler_as_integers(
    tmp_path: Path,
) -> None:
    """A whole number inside a ``sampling_options`` cell becomes an integer.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbook.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The literal parser reads every number as a float. Regression: Prevents the cell
    ``{'max_iterations',5}`` from giving the float ``5.0``, which samplers that require a
    positive integer reject with ``TypeError``.
    """
    path = tmp_path / "sampling.xlsx"
    _write_xray_workbook(path)
    workbook = load_workbook(path)
    try:
        workbook["Other Options"].append(["sampling_options", "{'max_iterations',5}"])
        workbook.save(path)
    finally:
        workbook.close()
    domain, _ = parse_xray_workbook(path)
    value = dict(domain.sampling_options)["max_iterations"]
    assert value == 5
    assert type(value) is int


def test_excel_parser_validates_all_mutable_targets_before_io(tmp_path: Path) -> None:
    """An invalid runtime target preserves public domain configuration and revision.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents invalid runtime targets from mutating domain state before validation.
    """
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
def test_blank_optional_workbook_options_restore_defaults(
    tmp_path: Path, optional: str | None
) -> None:
    """Absent optional monitor/sample cells restore defaults before option validation.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.
    optional : str | None
        Blank optional cell value: None, empty text, or whitespace.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents blank optional cells from overriding defaults with invalid values.
    """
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


def _append_option(path: Path, name: str, value: object) -> None:
    """Append one ``Other Options`` row to an existing workbook fixture.

    Parameters
    ----------
    path : Path
        Workbook written by :func:`_write_xray_workbook`.
    name : str
        Exact option name for the ``Description`` cell.
    value : object
        Cell value for the ``Value`` cell.

    Returns
    -------
    None
        No return value. The workbook file changes in place.
    """
    workbook = load_workbook(path)
    try:
        workbook["Other Options"].append([name, value])
        workbook.save(path)
    finally:
        workbook.close()


@pytest.mark.parametrize(
    ("cell", "message"),
    [
        ("{'unknown_option',1}", "unknown_option"),
        ("{'requirement_space','omega 1'}", "requirement_space"),
        (1, "name/value pairs"),
    ],
)
def test_workbook_optimization_options_fail_when_the_workbook_is_read(
    tmp_path: Path, cell: str | int, message: str
) -> None:
    """An invalid ``optimization_options`` cell fails in the reader and changes no domain.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbooks.
    cell : str | int
        Name-value cell with one unknown key or one invalid value, or a number, which is not
        a name-value cell.
    message : str
        Expected fragment of the error message.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The reader builds the box options of the cell once. A valid cell with the batch-table
    names reads without error. Enumerated values follow the choice-name rule, which keeps
    spaces, so ``omega 1`` fails.

    Regression: An unknown key or an invalid value passed the reader and failed only at the
    first optimization, after the supplied domain had changed. A number raised
    ``TypeError`` instead of the documented ``ValueError``.
    """
    valid = tmp_path / "valid.xlsx"
    _write_xray_workbook(valid)
    _append_option(
        valid, "optimization_options", "{'trimming_slack',0.25;'maximum_trimming_passes',Inf}"
    )
    domain, _ = parse_xray_workbook(valid)
    domain.configure(optimization_options=None)
    revision = domain.revision
    invalid = tmp_path / "invalid.xlsx"
    _write_xray_workbook(invalid, monitor="3")
    _append_option(invalid, "optimization_options", cell)
    with pytest.raises(ValueError, match=f"optimization_options.*{message}"):
        parse_xray_workbook(invalid, domain_configuration=domain)
    assert domain.monitor == 2
    assert domain.optimization_options is None
    assert domain.revision == revision


def test_workbook_optimization_options_select_the_requirement_space(tmp_path: Path) -> None:
    """The ``optimization_options`` cell sets the requirement space of the box optimization.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbook.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: the reader rejected ``requirement_space`` in this cell, so a workbook could not
    choose the rule that labels samples acceptable and useful during the optimization.
    DesignOptRs reads the same cell to the same requirement space.
    """
    path = tmp_path / "requirement_space.xlsx"
    _write_xray_workbook(path)
    _append_option(path, "optimization_options", "{'requirement_space','Omega1'}")
    domain, _ = parse_xray_workbook(path)
    assert dict(cast(Mapping[str, object], domain.optimization_options)) == {
        "requirement_space": "Omega1"
    }


def test_other_options_numbers_accept_a_decimal_comma(tmp_path: Path) -> None:
    """A real-scalar option reads a decimal comma, as the numeric sheets do.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbooks.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    A comma is always a decimal separator here, so ``1,5`` is the fractional count 1.5, which
    ``monitor`` rejects.

    Regression: The same ``Other Options`` cell read as 2 in DesignOptRs and failed in
    DesignOptPy.
    """
    path = tmp_path / "comma.xlsx"
    _write_xray_workbook(path, monitor="2,0")
    _append_option(path, "patch_alpha", "0,5")
    domain, _ = parse_xray_workbook(path)
    assert domain.monitor == 2
    assert domain.patch_alpha == 0.5
    fractional = tmp_path / "fractional.xlsx"
    _write_xray_workbook(fractional, monitor="1,5")
    with pytest.raises(ValueError, match="monitor"):
        parse_xray_workbook(fractional)


def test_workbook_sets_the_evaluation_batch_size(tmp_path: Path) -> None:
    """The Other Options row ``maximum_evaluation_batch_size`` sets the domain batch size.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbooks.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The row value ``2,0`` reads a decimal comma, as the other real-scalar options do, so it is
    the count 2. The shorter name ``batch_size`` is not a domain field, so the reader rejects it
    as an unknown name.

    Regression: the shared workbook name of the evaluation batch size is rejected.
    """
    path = tmp_path / "batch.xlsx"
    _write_xray_workbook(path)
    _append_option(path, "maximum_evaluation_batch_size", "2,0")
    domain, _ = parse_xray_workbook(path)
    assert domain.maximum_evaluation_batch_size == 2
    short = tmp_path / "short.xlsx"
    _write_xray_workbook(short)
    _append_option(short, "batch_size", 2)
    with pytest.raises(ValueError, match="batch_size"):
        parse_xray_workbook(short)


def test_workbook_vector_physical_limits_apply_per_physical_measure(tmp_path: Path) -> None:
    """Vector physical-limit rows give one limit per stored physical measure column.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbook.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The rows ``physical_lower`` = ``[-1 -2]`` (one row) and ``physical_upper`` = ``[0;0]`` (one
    column) give the limits ``[-1, 0]`` for ``p1`` and ``[-2, 0]`` for ``p2``. The first stored
    row has the physical measures ``(-1.5, -1.5)``: ``p1`` lies below its lower limit -1, so the
    row is physically infeasible. The second row has ``(-0.5, -1.5)``: both lie inside their
    limits, so it is physically feasible. A swapped vector would give the opposite labels.

    Regression: a workbook vector limit is rejected, or a vector entry applies to the wrong column.
    """
    path = tmp_path / "physical_vector.xlsx"
    _write_xray_workbook(path)
    workbook = load_workbook(path)
    try:
        sheet = workbook.create_sheet("Stored Samples")
        sheet.append(["x", "y", "q", "p1", "p2"])
        sheet.append([3, 0.1, 0.5, -1.5, -1.5])
        sheet.append([4, 0.2, 0.5, -0.5, -1.5])
        options = workbook["Other Options"]
        options.append(["physical_feasibility_columns", "{'p1','p2'}"])
        options.append(["physical_lower", "[-1 -2]"])
        options.append(["physical_upper", "[0;0]"])
        workbook.save(path)
    finally:
        workbook.close()
    domain, session = parse_xray_workbook(path)
    np.testing.assert_array_equal(domain.physical_lower, [-1.0, -2.0])
    np.testing.assert_array_equal(domain.physical_upper, [0.0, 0.0])
    projection = session.evaluate_projections()[0]
    assert isinstance(projection, StoredProjectionEvaluation)
    np.testing.assert_array_equal(projection.rows.is_feasible, [False, True])


@pytest.mark.parametrize(
    ("parameter", "upper", "expected"),
    [
        ("1d0", "1", 1.0),
        ("1_000", "1", None),
        ("1", "1e999", None),
    ],
)
def test_numeric_sheet_text_uses_the_shared_number_token(
    tmp_path: Path, parameter: str, upper: str, expected: float | None
) -> None:
    """Numeric sheet text is one number token of the shared grammar.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbook.
    parameter : str
        Text of the ``Constant Parameters`` value cell.
    upper : str
        Text of the ``Critical Upper Value`` cell.
    expected : float | None
        Expected parameter value, or None when the workbook must fail.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    ``1d0`` uses the Fortran-style exponent of the grammar. ``1_000`` is a Python-only number
    form. ``1e999`` overflows to infinity; only ``inf`` or ``infinity`` text gives infinity.

    Regression: The same text read as a number in one reader and failed in the other.
    """
    path = tmp_path / "numbers.xlsx"
    _write_xray_workbook(path, qoi_upper=upper)
    workbook = load_workbook(path)
    try:
        workbook["Constant Parameters"]["E2"] = parameter
        workbook.save(path)
    finally:
        workbook.close()
    if expected is None:
        with pytest.raises(ValueError, match="numeric workbook entry"):
            parse_xray_workbook(path)
    else:
        domain, _ = parse_xray_workbook(path)
        assert domain.parameters[0].value == expected


def test_quantity_active_column_deactivates_a_requirement(tmp_path: Path) -> None:
    """The optional ``Active`` column decides whether a quantity is active.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbook.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    False makes the quantity inactive. A blank cell keeps the quantity active.

    Regression: An inactive quantity of a DesignOptRs workbook became active in DesignOptPy,
    because the reader ignored the column.
    """
    path = tmp_path / "active.xlsx"
    _write_xray_workbook(path)
    workbook = load_workbook(path)
    try:
        sheet = workbook["Quantities of Interest"]
        sheet["I1"] = "Active"
        sheet["I2"] = False
        sheet.append(["r", "", "", "", "", "2", "", "red", None])
        workbook.save(path)
    finally:
        workbook.close()
    domain, _ = parse_xray_workbook(path)
    assert [quantity.active for quantity in domain.quantities_of_interest] == [False, True]


def test_workbook_validates_the_final_small_workload_once(tmp_path: Path) -> None:
    """Explicit pairs and sample count override expensive intermediate defaults.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents intermediate defaults from rejecting a valid final projection workload.
    """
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
        "Other Options": [["Description", "Value"], ["number_samples_per_plot", 1]],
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
    """Workbook pairs follow the same uniqueness contract before a controller renders them.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents duplicate plot pairs from reaching projection rendering.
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
        "Other Options": [["Description", "Value"], ["number_samples_per_plot", 2]],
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

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.
    lower : float
        Finite lower bound or vector of lower coordinate bounds.
    upper : float
        Finite upper bound or vector of upper coordinate bounds.
    supplied_lower : float | None
        Explicit solution-box lower endpoint, or None to request the quarter-point default.
    supplied_upper : float | None
        Explicit solution-box upper endpoint, or None to request the three-quarter-point
        default.
    scale : float
        Finite coordinate or objective scale used by the controlled numerical fixture.
    expected : list
        Analytically expected scalar, coordinate values, or score for this parameterized
        case.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents overflowing arithmetic from corrupting default quarter-point bounds.

    Quarter points are representable even when a midpoint sum or full width overflows.
    Literal scaled expectations come from each interval's one-quarter and three-quarter
    points.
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
    """Optional limits and required numerical values all require usable caches.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.
    location : tuple
        Sheet name and coordinate of the numeric cell replaced by an uncached formula.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents uncached formulas from silently becoming blank numeric defaults.
    """
    path = tmp_path / "uncached.xlsx"
    _book(path, formula_cell=location)
    with pytest.raises(ValueError, match="uncached formula"):
        parse_xray_workbook(path, evaluator=_mapping)


@pytest.mark.parametrize("upper, expected_good", [(None, True), (0.1, False)])
def test_intentional_blank_limit_remains_unlimited_and_literal_limit_is_enforced(
    tmp_path: Path, upper: str | float | None, expected_good: bool
) -> None:
    """Real blank limits retain their meaning as an unlimited bound independently of formulas.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.
    upper : str | float | None
        Finite upper bound or vector of upper coordinate bounds.
    expected_good : bool
        Expected Boolean performance label for the known response 0.25.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents literal requirements and intentional blank limits from sharing a meaning.
    """
    path = tmp_path / "literal.xlsx"
    _book(path, qoi_upper=upper)
    domain, session = parse_xray_workbook(path, evaluator=_mapping)
    projection = session.evaluate_projections()[0]
    np.testing.assert_array_equal(projection.is_good, [expected_good, expected_good])
    if upper is None:
        assert np.isposinf(domain.quantities_of_interest[0].upper)


def test_cached_formula_limit_is_read_as_the_numeric_requirement(tmp_path: Path) -> None:
    """A cached formula and its literal equivalent classify the same known measure.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents ignoring a usable numeric formula cache when labeling responses.
    """
    path = tmp_path / "cached.xlsx"
    _book(path, qoi_upper="=1/10")

    def cache(name: str, xml: bytes) -> bytes:
        """Supply an Excel-compatible cached value for the controlled formula cell.

        Parameters
        ----------
        name : str
            Workbook archive member name used to select the worksheet to rewrite.
        xml : bytes
            Worksheet Extensible Markup Language (XML) bytes to transform.

        Returns
        -------
        bytes
            Transformed worksheet XML bytes; unrelated archive members remain unchanged.
        """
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
    """Nonempty formula caches must still carry usable numeric requirement evidence.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.
    cache_type : str
        Excel cell type of the deliberately unusable formula cache.
    cache_value : str
        Error text or NaN text stored as the deliberately unusable formula result.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents invalid formula caches from disabling a requirement.
    """
    path = tmp_path / "unusable-cache.xlsx"
    _book(path, qoi_upper="=1/10")

    def cache(name: str, xml: bytes) -> bytes:
        """Supply a controlled unusable error or NaN cache for the formula cell.

        Parameters
        ----------
        name : str
            Workbook archive member name used to select the worksheet to rewrite.
        xml : bytes
            Worksheet Extensible Markup Language (XML) bytes to transform.

        Returns
        -------
        bytes
            Transformed worksheet XML bytes; unrelated archive members remain unchanged.
        """
        if name.endswith("sheet3.xml"):
            value = (f'<c r="F2" t="{cache_type}"><f>1/10</f><v>{cache_value}</v></c>').encode()
            return re.sub(rb'<c r="F2"[^>]*>.*?</c>', value, xml)
        return xml

    _rewrite(path, cache)
    with pytest.raises(ValueError, match="numeric cache"):
        parse_xray_workbook(path, evaluator=_mapping)


def test_workbook_byte_cap_rejects_before_archive_reading(tmp_path: Path) -> None:
    """Workbook byte admission rejects the controlled input before parsing a ZIP archive.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents oversized files from reaching workbook archive parsing.
    """
    filename = tmp_path / "oversized.xlsx"
    filename.write_bytes(b"more than four bytes")
    with pytest.raises(ValueError, match="bytes"):
        parse_xray_workbook(filename, input_limits=InputLimits(maximum_file_bytes=4))


def test_malformed_workbook_archive_reports_container_rejection(tmp_path: Path) -> None:
    """A non-ZIP workbook input reports the project container diagnostic.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents malformed archives from escaping the workbook container diagnostic.
    """
    malformed = tmp_path / "malformed.xlsx"
    malformed.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="ZIP"):
        parse_xray_workbook(malformed)


def test_declared_sheet_cap_rejects_before_reader_allocation(tmp_path: Path) -> None:
    """Workbook metadata declares three sheets under an explicit two-sheet cap.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents declared sheet counts from bypassing admission limits.
    """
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

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents declared worksheet ranges from bypassing the row limit.

    The rewritten archive keeps every other member, so admission reaches the worksheet row
    cap.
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

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.
    dimension : str
        Worksheet-dimension mode: missing or understated as A1.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents inaccurate worksheet dimensions from hiding data or evading limits.
    """
    path = tmp_path / "dimensions.xlsx"
    _book(path)

    def change(name: str, xml: bytes) -> bytes:
        """Remove or reduce each worksheet's dimension declaration.

        Parameters
        ----------
        name : str
            Workbook archive member name used to select the worksheet to rewrite. Unused by this
            callback.
        xml : bytes
            Worksheet Extensible Markup Language (XML) bytes to transform.

        Returns
        -------
        bytes
            Transformed worksheet XML bytes; unrelated archive members remain unchanged.
        """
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
    """Actual Extensible Markup Language (XML) coordinates cannot evade a column cap with a
    small declaration.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents sparse far-column cells from bypassing worksheet admission.
    """
    path = tmp_path / "sparse.xlsx"
    _book(path)

    def sparse(name: str, xml: bytes) -> bytes:
        """Place one controlled cell outside the bounded reader's admitted extent.

        Parameters
        ----------
        name : str
            Workbook archive member name used to select the worksheet to rewrite.
        xml : bytes
            Worksheet Extensible Markup Language (XML) bytes to transform.

        Returns
        -------
        bytes
            Transformed worksheet XML bytes; unrelated archive members remain unchanged.
        """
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
    """A three-cell cap rejects the controlled workbook, whose first sheet has more cells.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents oversized worksheets from partially mutating the supplied domain.
    """
    path = tmp_path / "cells.xlsx"
    _book(path)
    limited = XRayDomain()
    with pytest.raises(ValueError, match="maximum_cells"):
        parse_xray_workbook(
            path, limited, evaluator=_mapping, input_limits=InputLimits(maximum_cells=3)
        )
    assert not limited.variables


def test_declared_theme_byte_cap_rejects_before_reader_allocation(tmp_path: Path) -> None:
    """Archive metadata rejects a nine-byte theme under an eight-byte cap.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents oversized theme members from reaching the workbook reader.
    """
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

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents entity-bearing theme data from supplying trusted colors.

    Defensive Extensible Markup Language (XML) parsing rejects entity-bearing theme content.
    The violation cell's theme fill then has no resolved color.
    """
    filename = tmp_path / "unsafe-theme.xlsx"
    _write_xray_workbook(filename, theme=b"<!DOCTYPE theme [<!ENTITY x 'x'>]><theme>&x;</theme>")
    domain, _ = parse_xray_workbook(filename)
    assert_allclose(
        domain.quantities_of_interest[0].violation_color, [238 / 255, 102 / 255, 119 / 255]
    )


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

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.
    theme_index : int
        Nonnegative Excel theme color index used by the violation-cell fill.
    theme : bytes
        Office theme XML bytes embedded in the workbook fixture.
    expected : list
        Analytically expected scalar, coordinate values, or score for this parameterized
        case.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents Excel theme indices from selecting the wrong color scheme entry.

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

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.
    omit_options : bool
        Whether to omit the required Other Options sheet and exercise missing-sheet
        handling.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents workbook handles from leaking after parsing or a missing-sheet error.

    On Windows, an open archive handle blocks deletion. Deleting the file therefore detects
    a reader that the parser did not close.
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


def test_parsed_workbook_records_its_path_size_time_and_digest(tmp_path: Path) -> None:
    """The reader records the resolved path, size, UTC time, and SHA-256 digest of the file.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbook.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    ``os.utime`` sets the modification time to 951,827,696.1234567 s after the Unix epoch, a
    multiple of 100 ns (the Windows time resolution). In the proleptic Gregorian calendar this
    is 2000-02-29T12:34:56.1234567Z, so the record holds the nine-digit fraction
    ``123456700``. The digest is the SHA-256 digest of the same file bytes. The session record
    writes the same four fields.

    Regression: the import loses its provenance or writes another time format.
    """
    path = tmp_path / "identity.xlsx"
    _write_xray_workbook(path)
    moment = 951_827_696_123_456_700
    os.utime(path, ns=(moment, moment))
    domain, session = parse_xray_workbook(path)
    record = domain.source_workbook
    assert record is not None
    assert record.path == str(path.resolve())
    assert record.size_bytes == path.stat().st_size
    assert record.modified_utc == "2000-02-29T12:34:56.123456700Z"
    assert record.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert session.session_record()["source_workbook"] == {
        "path": record.path,
        "size_bytes": record.size_bytes,
        "modified_utc": record.modified_utc,
        "sha256": record.sha256,
    }


def test_source_workbook_is_not_a_computation_input(tmp_path: Path) -> None:
    """Removing the workbook identity keeps a committed projection current.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbook.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The identity is provenance. It is not part of the declared computation inputs, so a
    change of it cannot make a result stale. A domain without it records the unavailable tag.

    Regression: provenance makes evidence stale.
    """
    path = tmp_path / "provenance.xlsx"
    _write_xray_workbook(path)
    domain, session = parse_xray_workbook(path, evaluator=_mapping)
    session.evaluate_projections(rng=0)
    domain.configure(source_workbook=None)
    assert session.is_current("projection")
    assert session.session_record()["source_workbook"] == {"state": "unavailable"}


def _set_violation_color(path: Path, text: str) -> None:
    """Write one text into the first ``Color of points where violated`` cell of a workbook.

    Parameters
    ----------
    path : Path
        Workbook written by :func:`_write_xray_workbook`.
    text : str
        Cell text.

    Returns
    -------
    None
        No return value. The workbook file changes in place.
    """
    workbook = load_workbook(path)
    try:
        workbook["Quantities of Interest"]["H2"] = text
        workbook.save(path)
    finally:
        workbook.close()


@pytest.mark.parametrize("text", ["none", "None", " NONE "])
def test_violation_color_none_is_rejected(tmp_path: Path, text: str) -> None:
    """The violation color text ``none`` raises instead of drawing black markers.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbooks.
    text : str
        A spelling of ``none``: lowercase, capitalized, or uppercase with surrounding spaces.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The reader removes the surrounding white space and compares the text without ASCII letter
    case. Matplotlib converts ``none`` to black, so without the check the request for no color
    would draw black markers. Another name in the same cell keeps its color: ``red`` is
    ``(1, 0, 0)``.

    Regression: the text ``none`` silently draws black violation markers.
    """
    rejected = tmp_path / "none.xlsx"
    _write_xray_workbook(rejected)
    _set_violation_color(rejected, text)
    with pytest.raises(ValueError, match=r"the color 'none' draws nothing; choose a visible color"):
        parse_xray_workbook(rejected)
    accepted = tmp_path / "red.xlsx"
    _write_xray_workbook(accepted)
    _set_violation_color(accepted, "red")
    domain, _ = parse_xray_workbook(accepted)
    assert domain.quantities_of_interest[0].violation_color == (1.0, 0.0, 0.0)


def _ods_cell(value: str | float | None, attributes: str = "") -> str:
    """Return one OpenDocument cell: text, a float, or a blank cell.

    Parameters
    ----------
    value : str | float | None
        Text, number, or ``None`` for a blank cell.
    attributes : str, default=""
        Further cell attributes, such as a style name.

    Returns
    -------
    str
        ``table:table-cell`` element text.
    """
    if value is None:
        return f"<table:table-cell {attributes}/>"
    if isinstance(value, str):
        return (
            f'<table:table-cell office:value-type="string" {attributes}>'
            f"<text:p>{value}</text:p></table:table-cell>"
        )
    return f'<table:table-cell office:value-type="float" office:value="{value!r}" {attributes}/>'


def _ods_table(name: str, rows: Sequence[Sequence[str]]) -> str:
    """Return a named sheet of cell elements without white space between them.

    Parameters
    ----------
    name : str
        Sheet name.
    rows : Sequence[Sequence[str]]
        Cell element texts of each row.

    Returns
    -------
    str
        ``table:table`` element text.
    """
    body = "".join(f"<table:table-row>{''.join(row)}</table:table-row>" for row in rows)
    return f'<table:table table:name="{name}">{body}</table:table>'


_QUANTITY_HEADERS = (
    "Variable Name",
    "Display Name",
    "Description",
    "Unit",
    "Critical Lower Value",
    "Critical Upper Value",
    "Text when violated",
    "Color of points where violated",
)
# The xray-workbook case of G332-opendocument-readers.json: the blank violation color cell of
# q uses the automatic style ce1, whose parent common style Accent holds the background.
_ODS_XRAY_CONTENT = content_text(
    _ods_table(
        "Design Variables",
        [
            [
                _ods_cell(header)
                for header in (
                    "Variable Name",
                    "Display Name",
                    "Description",
                    "Unit",
                    "Design Space Lower Bound",
                    "Design Space Upper Bound",
                    "Solution Box Lower Bound",
                    "Solution Box Upper Bound",
                )
            ],
            [_ods_cell(item) for item in ("x", None, None, "m", 0.0, 10.0, 2.0, 8.0)],
            [_ods_cell(item) for item in ("y", "Y", None, None, -1.0, 1.0, -0.5, 0.5)],
        ],
    )
    + _ods_table(
        "Constant Parameters",
        [
            [_ods_cell(header) for header in ("Variable Name", "Display Name", "Description")]
            + [_ods_cell(header) for header in ("Unit", "Value")],
            [_ods_cell(item) for item in ("p", None, None, None, 2.5)],
        ],
    )
    + _ods_table(
        "Quantities of Interest",
        [
            [_ods_cell(header) for header in _QUANTITY_HEADERS],
            [_ods_cell(item) for item in ("q", None, None, "N", None, 1.0, "too high")]
            + [_ods_cell(None, 'table:style-name="ce1"')],
        ],
    )
    + _ods_table(
        "Desired Plots",
        [
            [_ods_cell("Design Variable x-axis"), _ods_cell("Design Variable y-axis")],
            [_ods_cell("x"), _ods_cell("y")],
        ],
    )
    + _ods_table(
        "Other Options",
        [
            [_ods_cell("Description"), _ods_cell("Value")],
            [_ods_cell("number_samples_per_plot"), _ods_cell(100.0)],
        ],
    ),
    automatic_styles=(
        '<style:style style:name="ce1" style:family="table-cell" style:parent-style-name="Accent"/>'
    ),
)
_ODS_XRAY_STYLES = (
    f'<?xml version="1.0" encoding="UTF-8"?><office:document-styles {NAMESPACES}>'
    '<office:styles><style:style style:name="Accent" style:family="table-cell">'
    '<style:table-cell-properties fo:background-color="#4477aa"/></style:style>'
    "</office:styles></office:document-styles>"
)


def test_opendocument_xray_workbook_reads_values_and_background_fills(tmp_path: Path) -> None:
    """An ``.ods`` X-Ray workbook gives the records and the background fill of a blank color cell.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the archive.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The ``xray-workbook`` case of ``G332-opendocument-readers.json``. The violation color cell of
    ``q`` is blank, so the reader resolves its fill: the automatic style ``ce1`` has no
    background, and its parent common style ``Accent`` of ``styles.xml`` holds ``#4477aa``. A
    blank lower limit removes that side. The workbook names no desired pair other than
    ``(x, y)``, the pair ``(0, 1)``.

    Regression: an ``.ods`` X-Ray workbook is rejected, or its fill colors become the default red.
    """
    path = write_opendocument(tmp_path / "xray.ods", _ODS_XRAY_CONTENT, styles_xml=_ODS_XRAY_STYLES)
    domain, _ = parse_xray_workbook(path)
    assert [item.name for item in domain.variables] == ["x", "y"]
    assert_allclose(domain.design_space.lower, [0.0, -1.0])
    assert_allclose(domain.design_space.upper, [10.0, 1.0])
    assert_allclose(domain.solution_box.lower, [2.0, -0.5])
    assert_allclose(domain.solution_box.upper, [8.0, 0.5])
    (quantity,) = domain.quantities_of_interest
    assert quantity.name == "q"
    assert np.isneginf(quantity.lower)
    assert quantity.upper == 1.0
    assert quantity.violation_color == (0x44 / 255, 0x77 / 255, 0xAA / 255)
    assert domain.desired_pairs == ((0, 1),)
    assert domain.number_samples_per_plot == 100
