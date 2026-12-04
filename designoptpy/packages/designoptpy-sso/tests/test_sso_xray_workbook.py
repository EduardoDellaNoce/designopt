# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the Box X-Ray workbook reader: XLSX and OpenDocument parsing,
validation before any domain change, and resource limits."""

from __future__ import annotations

import hashlib
import io
import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import IO, cast
from unittest.mock import patch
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
    """Stored columns map by name, explicit infinity is kept, and physical columns are read."""
    path = tmp_path / "stored.xlsx"
    _write_xray_workbook(path)
    workbook = load_workbook(path)
    try:
        sheet = workbook.create_sheet("Stored Samples")
        # The column order differs from the record order, so a positional
        # importer would attach wrong responses.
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
    """Explicit stored data replaces a malformed sheet and its physical option without error."""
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
    """Explicit stored data skips the row limit of the replaced sheet, which counts when read."""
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
    """A blank physical-column option means none; a malformed one fails and names the option."""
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
    """Stored rows in a model workbook fail before the domain or its revision changes."""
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
        """Return the deficit sum(samples**2) - 0.5 and no physical columns."""
        performance = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(performance, np.empty((samples.shape[0], 0)))


def _variables() -> tuple[DesignVariable, ...]:
    """Return two bounded design variables, x and y, with distinct display metadata."""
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
    monitor, number_samples, qoi_lower, qoi_upper : str | int | float | None
        Literal cell values; a blank value requests the default or an inactive limit.
    omit_options : bool
        Whether to omit the required Other Options sheet.
    theme_index : int
        Excel theme color index of the violation-cell fill.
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
        # The default index 4 is accent1 of the fixture theme: 336699, or (0.2, 0.4, 0.6).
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
        """Return a performance deficit of -1 and a physical deficit of +1."""
        return DesignEvaluation(-np.ones((len(samples), 1)), np.ones((len(samples), 1)))


def _book(
    path: Path,
    *,
    qoi_upper: str | float | None = 0.1,
    formula_cell: tuple[str, str] | None = None,
    design_bounds: tuple[float, float, float | None, float | None] | None = None,
) -> None:
    """Write the five-sheet layout with small literal rows.

    Parameters
    ----------
    formula_cell : tuple[str, str] | None
        Sheet name and coordinate that receive a formula with no cached result.
    design_bounds : tuple | None
        Design space lower and upper bounds and solution box lower and upper values of x.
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
    """Rewrite the worksheet XML members of a workbook and keep every other member.

    Parameters
    ----------
    transform : Callable[[str, bytes], bytes]
        Called with each worksheet member name and its XML bytes; returns the new bytes.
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
    """Return the known measure 0.25, above the literal 0.1 requirement limit."""
    return np.full((len(samples), 1), 0.25)


def test_excel_parser_reads_the_workbook_schema_and_reuses_objects(tmp_path: Path) -> None:
    """Parsing fills the supplied domain and session objects and clears stale projections."""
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
    # The blank lower box bound of x defaults to the quarter point 2.5 of [0, 10].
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
    "name",
    [
        "Number Of Samples Per Plot",
        "NumberOfSamplesPerPlot",
        " monitor",
        "evaluator",
        "source_workbook",
    ],
)
@pytest.mark.parametrize("value", ["2", None])
def test_workbook_option_names_are_exact_file_option_names(
    tmp_path: Path, name: str, value: str | None
) -> None:
    """An option name that is not an exact file option fails, with or without a value."""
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
    """An option row with a white-space name is a blank row, not an unknown name."""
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
    """A blank option or ``[]`` keeps the supplied domain value, and ``''`` stays text."""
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
    """A whole number inside a ``sampling_options`` cell reaches the sampler as an integer."""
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
    # The literal parser reads every number as a float; samplers reject 5.0.
    assert type(value) is int


def test_excel_parser_validates_all_mutable_targets_before_io(tmp_path: Path) -> None:
    """An invalid session target fails before the domain configuration or revision changes."""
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
    """Blank optional monitor and sample cells restore the defaults before option validation."""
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
    """Append one ``Other Options`` row to a workbook in place."""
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
        # Enumerated values keep spaces under the choice-name rule, so this fails.
        ("{'requirement_space','omega 1'}", "requirement_space"),
        (1, "name/value pairs"),
    ],
)
def test_workbook_optimization_options_fail_when_the_workbook_is_read(
    tmp_path: Path, cell: str | int, message: str
) -> None:
    """An invalid ``optimization_options`` cell fails in the reader and changes no domain."""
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
    # The invalid workbook sets monitor 3, so 2 shows that the domain did not change.
    assert domain.monitor == 2
    assert domain.optimization_options is None
    assert domain.revision == revision


def test_workbook_optimization_options_select_the_requirement_space(tmp_path: Path) -> None:
    """The ``optimization_options`` cell sets the requirement space of the box optimization."""
    path = tmp_path / "requirement_space.xlsx"
    _write_xray_workbook(path)
    _append_option(path, "optimization_options", "{'requirement_space','Omega1'}")
    domain, _ = parse_xray_workbook(path)
    assert dict(cast(Mapping[str, object], domain.optimization_options)) == {
        "requirement_space": "Omega1"
    }


def test_workbook_sets_the_boolean_work_options(tmp_path: Path) -> None:
    """Other Options rows set ``reuse_unchanged_projections`` and ``batch_across_pairs``."""
    path = tmp_path / "work.xlsx"
    _write_xray_workbook(path)
    _append_option(path, "reuse_unchanged_projections", True)
    _append_option(path, "batch_across_pairs", "true")
    domain, _ = parse_xray_workbook(path)
    assert domain.reuse_unchanged_projections is True
    assert domain.batch_across_pairs is True


def test_other_options_numbers_accept_a_decimal_comma(tmp_path: Path) -> None:
    """A real-scalar option reads a decimal comma, as the numeric sheets do."""
    path = tmp_path / "comma.xlsx"
    _write_xray_workbook(path, monitor="2,0")
    _append_option(path, "patch_alpha", "0,5")
    domain, _ = parse_xray_workbook(path)
    assert domain.monitor == 2
    assert domain.patch_alpha == 0.5
    fractional = tmp_path / "fractional.xlsx"
    # A comma is always a decimal separator, so 1,5 is the fractional count 1.5.
    _write_xray_workbook(fractional, monitor="1,5")
    with pytest.raises(ValueError, match="monitor"):
        parse_xray_workbook(fractional)


def test_workbook_sets_the_evaluation_batch_size(tmp_path: Path) -> None:
    """The ``maximum_evaluation_batch_size`` option row sets the domain batch size."""
    path = tmp_path / "batch.xlsx"
    _write_xray_workbook(path)
    _append_option(path, "maximum_evaluation_batch_size", "2,0")
    domain, _ = parse_xray_workbook(path)
    assert domain.maximum_evaluation_batch_size == 2
    short = tmp_path / "short.xlsx"
    _write_xray_workbook(short)
    # batch_size is not a domain field, so the reader rejects it as an unknown name.
    _append_option(short, "batch_size", 2)
    with pytest.raises(ValueError, match="batch_size"):
        parse_xray_workbook(short)


def test_workbook_vector_physical_limits_apply_per_physical_measure(tmp_path: Path) -> None:
    """Vector physical-limit rows give one limit per stored physical measure column."""
    path = tmp_path / "physical_vector.xlsx"
    _write_xray_workbook(path)
    workbook = load_workbook(path)
    try:
        sheet = workbook.create_sheet("Stored Samples")
        sheet.append(["x", "y", "q", "p1", "p2"])
        # The limits are [-1, 0] for p1 and [-2, 0] for p2. Row 1 has p1 = -1.5 < -1, so it
        # is physically infeasible. Row 2 is inside both limits. A swapped vector would
        # give the opposite labels.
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


def test_workbook_replaces_physical_limits_of_a_supplied_domain(tmp_path: Path) -> None:
    """A workbook loads new physical limits into a domain whose old limits do not overlap them."""
    paths = []
    for name, lower, upper in (("old", "-1", "0"), ("new", "5", "10")):
        path = tmp_path / f"{name}.xlsx"
        _write_xray_workbook(path)
        workbook = load_workbook(path)
        try:
            workbook["Other Options"].append(["physical_lower", lower])
            workbook["Other Options"].append(["physical_upper", upper])
            workbook.save(path)
        finally:
            workbook.close()
        paths.append(path)
    domain, _ = parse_xray_workbook(paths[0])
    parsed, _ = parse_xray_workbook(paths[1], domain_configuration=domain)
    assert parsed is domain
    np.testing.assert_array_equal(domain.physical_lower, 5.0)
    np.testing.assert_array_equal(domain.physical_upper, 10.0)


@pytest.mark.parametrize(
    ("parameter", "upper", "expected"),
    [
        # Fortran-style exponent of the shared grammar.
        ("1d0", "1", 1.0),
        # Python-only number form.
        ("1_000", "1", None),
        # Overflows to infinity; only inf or infinity text gives infinity.
        ("1", "1e999", None),
    ],
)
def test_numeric_sheet_text_uses_the_shared_number_token(
    tmp_path: Path, parameter: str, upper: str, expected: float | None
) -> None:
    """Numeric sheet text is one number token of the shared number grammar."""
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
    """The optional ``Active`` column decides whether a quantity is active."""
    path = tmp_path / "active.xlsx"
    _write_xray_workbook(path)
    workbook = load_workbook(path)
    try:
        sheet = workbook["Quantities of Interest"]
        sheet["I1"] = "Active"
        sheet["I2"] = False
        # The blank Active cell of r keeps that quantity active.
        sheet.append(["r", "", "", "", "", "2", "", "red", None])
        workbook.save(path)
    finally:
        workbook.close()
    domain, _ = parse_xray_workbook(path)
    assert [quantity.active for quantity in domain.quantities_of_interest] == [False, True]


def test_workbook_plot_pairs_and_sample_count_keep_the_final_projection_small(
    tmp_path: Path,
) -> None:
    """Explicit plot pairs and sample count override expensive intermediate defaults."""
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
    """Duplicate desired plot rows fail before they reach projection rendering."""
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
    """Blank box bounds use finite quarter points; supplied bounds keep their values."""
    path = tmp_path / "bounds.xlsx"
    _book(path, design_bounds=(lower, upper, supplied_lower, supplied_upper))
    domain, _ = parse_xray_workbook(path, evaluator=_mapping)
    variable = domain.variables[0]
    bounds = np.array([variable.box_lower, variable.box_upper])
    assert np.isfinite(bounds).all()
    assert lower <= variable.box_lower <= variable.box_upper <= upper
    # Expected values are the one-quarter and three-quarter points divided by scale.
    # They stay finite where the midpoint sum or the full width overflows.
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
    """An uncached formula in a numeric cell fails instead of acting as a blank cell."""
    path = tmp_path / "uncached.xlsx"
    _book(path, formula_cell=location)
    with pytest.raises(ValueError, match="uncached formula"):
        parse_xray_workbook(path, evaluator=_mapping)


@pytest.mark.parametrize("upper, expected_good", [(None, True), (0.1, False)])
def test_intentional_blank_limit_remains_unlimited_and_literal_limit_is_enforced(
    tmp_path: Path, upper: str | float | None, expected_good: bool
) -> None:
    """A blank limit is unlimited and a literal limit is enforced."""
    path = tmp_path / "literal.xlsx"
    _book(path, qoi_upper=upper)
    domain, session = parse_xray_workbook(path, evaluator=_mapping)
    projection = session.evaluate_projections()[0]
    # _mapping returns 0.25: good with no limit, bad above the literal limit 0.1.
    np.testing.assert_array_equal(projection.is_good, [expected_good, expected_good])
    if upper is None:
        assert np.isposinf(domain.quantities_of_interest[0].upper)


def test_cached_formula_limit_is_read_as_the_numeric_requirement(tmp_path: Path) -> None:
    """A cached formula limit classifies a known measure as its literal value does."""
    path = tmp_path / "cached.xlsx"
    _book(path, qoi_upper="=1/10")

    def cache(name: str, xml: bytes) -> bytes:
        """Add the cached value 0.1 to the formula cell."""
        if name.endswith("sheet3.xml"):
            return re.sub(rb"<f>1/10</f><v(?:\s*/>|></v>)", b"<f>1/10</f><v>0.1</v>", xml)
        return xml

    _rewrite(path, cache)
    domain, session = parse_xray_workbook(path, evaluator=_mapping)
    assert domain.quantities_of_interest[0].upper == pytest.approx(0.1)
    # The known measure 0.25 exceeds the cached limit 0.1.
    np.testing.assert_array_equal(session.evaluate_projections()[0].is_good, [False, False])


@pytest.mark.parametrize("cache_type, cache_value", [("n", "NaN"), ("e", "#VALUE!")])
def test_unusable_formula_cache_does_not_become_an_unlimited_requirement(
    tmp_path: Path, cache_type: str, cache_value: str
) -> None:
    """An error or NaN formula cache fails instead of disabling the requirement."""
    path = tmp_path / "unusable-cache.xlsx"
    _book(path, qoi_upper="=1/10")

    def cache(name: str, xml: bytes) -> bytes:
        """Replace the formula cell with one that has an unusable cache."""
        if name.endswith("sheet3.xml"):
            value = (f'<c r="F2" t="{cache_type}"><f>1/10</f><v>{cache_value}</v></c>').encode()
            return re.sub(rb'<c r="F2"[^>]*>.*?</c>', value, xml)
        return xml

    _rewrite(path, cache)
    with pytest.raises(ValueError, match="numeric cache"):
        parse_xray_workbook(path, evaluator=_mapping)


def test_workbook_byte_cap_rejects_before_archive_reading(tmp_path: Path) -> None:
    """A file over the byte limit fails before the reader opens the ZIP archive."""
    filename = tmp_path / "oversized.xlsx"
    filename.write_bytes(b"more than four bytes")
    with pytest.raises(ValueError, match="bytes"):
        parse_xray_workbook(filename, input_limits=InputLimits(maximum_file_bytes=4))


def test_malformed_workbook_archive_reports_container_rejection(tmp_path: Path) -> None:
    """A non-ZIP workbook fails with the ZIP container diagnostic."""
    malformed = tmp_path / "malformed.xlsx"
    malformed.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="ZIP"):
        parse_xray_workbook(malformed)


def test_declared_sheet_cap_rejects_before_reader_allocation(tmp_path: Path) -> None:
    """A declared sheet count above the sheet limit fails before the reader allocates sheets."""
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
    """A declared worksheet range above the row limit fails before the reader allocates it."""
    declared = tmp_path / "declared-large.xlsx"
    _write_xray_workbook(declared)
    with ZipFile(declared) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    # Keep every other member so that admission reaches the worksheet row limit.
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
    """Cell coordinates, not a missing or understated dimension, set the read data and limits."""
    path = tmp_path / "dimensions.xlsx"
    _book(path)

    def change(name: str, xml: bytes) -> bytes:
        """Remove the worksheet dimension declaration or reduce it to A1."""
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
    """A sparse far-column cell fails the column limit despite a small declared dimension."""
    path = tmp_path / "sparse.xlsx"
    _book(path)

    def sparse(name: str, xml: bytes) -> bytes:
        """Add one cell in column XFD of the quantity sheet."""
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
    """A sheet over the cell limit fails before the supplied domain changes."""
    path = tmp_path / "cells.xlsx"
    _book(path)
    limited = XRayDomain()
    with pytest.raises(ValueError, match="maximum_cells"):
        parse_xray_workbook(
            path, limited, evaluator=_mapping, input_limits=InputLimits(maximum_cells=3)
        )
    assert not limited.variables


def test_declared_theme_byte_cap_rejects_before_reader_allocation(tmp_path: Path) -> None:
    """A declared theme size above the theme byte limit fails before the reader reads it."""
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
    """A theme with an entity declaration supplies no color, so the default red remains."""
    filename = tmp_path / "unsafe-theme.xlsx"
    _write_xray_workbook(filename, theme=b"<!DOCTYPE theme [<!ENTITY x 'x'>]><theme>&x;</theme>")
    domain, _ = parse_xray_workbook(filename)
    # (238, 102, 119) / 255 is EE6677, the default violation red.
    assert_allclose(
        domain.quantities_of_interest[0].violation_color, [238 / 255, 102 / 255, 119 / 255]
    )


@pytest.mark.parametrize(
    ("theme_index", "theme", "expected"),
    [
        # The scheme lists dk1, lt1, dk2, lt2, then the accents.
        # Excel numbers them lt1, dk1, lt2, dk2, then the accents.
        (0, _FIXTURE_THEME, [1.0, 1.0, 1.0]),
        # An lt2 entry with no valid color must not shift accent1 (index 4).
        (4, _FIXTURE_THEME.replace(b'val="EEEEEE"', b'val="broken"'), [0.2, 0.4, 0.6]),
    ],
    ids=["index-0-is-light-1", "invalid-entry-keeps-its-position"],
)
def test_theme_fill_resolves_the_excel_theme_color_index(
    tmp_path: Path, theme_index: int, theme: bytes, expected: list[float]
) -> None:
    """A theme fill resolves the Excel theme color index, not the scheme entry order."""
    filename = tmp_path / "theme-index.xlsx"
    _write_xray_workbook(filename, theme=theme, theme_index=theme_index)
    domain, _ = parse_xray_workbook(filename)
    assert_allclose(domain.quantities_of_interest[0].violation_color, expected, atol=1e-12)


@pytest.mark.parametrize("omit_options", [False, True])
def test_workbook_reader_releases_the_file_after_success_or_missing_sheet(
    tmp_path: Path, omit_options: bool
) -> None:
    """The reader releases the file after a success or after a missing-sheet error."""
    filename = tmp_path / "reader-close.xlsx"
    _write_xray_workbook(filename, omit_options=omit_options)
    # The digest, the archive check, and openpyxl all open the file through io.open.
    original_open = io.open
    streams: list[IO[bytes]] = []

    def recording_open(file: str | os.PathLike[str], *args: int | str | None) -> IO[bytes]:
        """Open a file as io.open does, and keep each stream of the workbook."""
        stream = cast(IO[bytes], original_open(file, *args))  # type: ignore[call-overload]
        if Path(file).resolve() == filename.resolve():
            streams.append(stream)
        return stream

    with patch("io.open", recording_open):
        if omit_options:
            with pytest.raises(ValueError, match="missing sheets"):
                parse_xray_workbook(filename)
        else:
            parse_xray_workbook(filename)
    assert streams
    assert all(stream.closed for stream in streams)


def test_parsed_workbook_records_its_path_size_time_and_digest(tmp_path: Path) -> None:
    """The reader records the resolved path, size, UTC time, and SHA-256 digest of the file."""
    path = tmp_path / "identity.xlsx"
    _write_xray_workbook(path)
    # This time is 2000-02-29T12:34:56.1234567Z, a multiple of 100 ns (the Windows time
    # resolution), so the record holds the nine-digit fraction 123456700.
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
    """Removing the workbook identity keeps a committed projection current."""
    path = tmp_path / "provenance.xlsx"
    _write_xray_workbook(path)
    domain, session = parse_xray_workbook(path, evaluator=_mapping)
    session.evaluate_projections(rng=0)
    # The identity is provenance, not a declared computation input.
    domain.configure(source_workbook=None)
    assert session.is_current("projection")
    assert session.session_record()["source_workbook"] == {"state": "unavailable"}


def _set_violation_color(path: Path, text: str) -> None:
    """Write one text into the first violation color cell of a workbook."""
    workbook = load_workbook(path)
    try:
        workbook["Quantities of Interest"]["H2"] = text
        workbook.save(path)
    finally:
        workbook.close()


@pytest.mark.parametrize("text", ["none", "None", " NONE "])
def test_violation_color_none_is_rejected(tmp_path: Path, text: str) -> None:
    """The violation color text ``none`` fails instead of drawing black markers."""
    rejected = tmp_path / "none.xlsx"
    _write_xray_workbook(rejected)
    _set_violation_color(rejected, text)
    with pytest.raises(ValueError, match=r"the color 'none' draws nothing; choose a visible color"):
        parse_xray_workbook(rejected)
    # Matplotlib converts 'none' to black. Another color name keeps its color.
    accepted = tmp_path / "red.xlsx"
    _write_xray_workbook(accepted)
    _set_violation_color(accepted, "red")
    domain, _ = parse_xray_workbook(accepted)
    assert domain.quantities_of_interest[0].violation_color == (1.0, 0.0, 0.0)


def _ods_cell(value: str | float | None, attributes: str = "") -> str:
    """Return one OpenDocument cell element: text, a float, or a blank cell for None."""
    if value is None:
        return f"<table:table-cell {attributes}/>"
    if isinstance(value, str):
        return (
            f'<table:table-cell office:value-type="string" {attributes}>'
            f"<text:p>{value}</text:p></table:table-cell>"
        )
    return f'<table:table-cell office:value-type="float" office:value="{value!r}" {attributes}/>'


def _ods_table(name: str, rows: Sequence[Sequence[str]]) -> str:
    """Return a named OpenDocument sheet with no white space between cell elements."""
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
    """An ``.ods`` workbook gives the records and the background fill of a blank color cell."""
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
    # The blank color cell takes the fill #4477aa of the parent style Accent.
    assert quantity.violation_color == (0x44 / 255, 0x77 / 255, 0xAA / 255)
    assert domain.desired_pairs == ((0, 1),)
    assert domain.number_samples_per_plot == 100
