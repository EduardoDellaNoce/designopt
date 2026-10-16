"""Check the designopt-xray command line: workbook binding, evaluator import, and seeding.

The command reads a five-sheet workbook, imports the evaluator named by MODULE:ATTRIBUTE, and
opens the window. A seed reproduces the projection samples. An invalid evaluator reference
fails before the workbook is read.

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
from xray_domains import (
    RadialDeficits,
)

from designopt.sso import XRayDomain, XRaySession
from designopt.xray.gui import main


def _write_mock_reader_xlsx(path: Path) -> None:
    """Write minimal XLSX ZIP metadata for the separate styled-cell reader doubles.

    Declare the five worksheet names, relationships, and empty worksheet content for preflight.
    The workbook double supplies row values, cell fills, and theme data during styled-cell reads.
    These separate inputs isolate archive admission from styled-value interpretation.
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
    """Provide the reader protocol for a value and mutable Excel fill metadata.

    Start with no fill. A workbook fixture can set a color source to exercise style resolution.
    """

    def __init__(self, value: object) -> None:
        """Store the supplied value and an initially absent foreground fill color."""
        self.value = value
        color = SimpleNamespace(type=None, rgb=None, indexed=None, theme=None, tint=0.0)
        self.fill = SimpleNamespace(fill_type=None, fgColor=color)


class _Sheet:
    """Expose literal worksheet rows through the styled-cell reader protocol.

    Cells retain fill metadata, so the parser can read values and colors from the same row.
    """

    def __init__(self, values: list[list[object]]) -> None:
        """Wrap the supplied header and data rows in styled-cell doubles."""
        self._rows = tuple(tuple(_Cell(value) for value in row) for row in values)

    def iter_rows(self, **options: object) -> tuple[tuple[_Cell, ...], ...]:
        """Return the controlled rows; this small fixture needs no reader option filtering."""
        return self._rows


class _Workbook:
    """Provide five configured sheets, a theme-colored quantity, and explicit close state.

    This double supplies styled cells and theme data after the ZIP fixture passes preflight.
    Comma-decimal text, blank bounds, and a theme fill exercise workbook value interpretation.
    It implements the reader protocol without opening Excel or a graphical window.
    """

    def __init__(self) -> None:
        """Build literal records and a five-color theme whose accent colors the quantity."""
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
        """Return the configured styled-cell sheet for the exact worksheet name."""
        return self._sheets[name]

    def close(self) -> None:
        """Record reader closure so tests can observe resource ownership."""
        self.closed = True


def test_command_line_entry_point_binds_workbook_evaluator_and_seed(tmp_path: Path) -> None:
    """The console script binds its workbook and reproduces projections with the same seed.

    Compare public session samples across runs. The test does not require a particular sequence
    of random-generator draws or specific sampled coordinates.
    """

    workbook = _Workbook()
    openpyxl_module = ModuleType("openpyxl")
    openpyxl_module.load_workbook = lambda *_args, **_kwargs: workbook  # type: ignore[attr-defined]
    model_module = ModuleType("xray_command_line_model")
    model_module.model = RadialDeficits()  # type: ignore[attr-defined]
    filename = tmp_path / "box.xlsx"
    _write_mock_reader_xlsx(filename)
    captured: dict[str, object] = {}

    def _record(
        domain: XRayDomain,
        session: XRaySession | None = None,
        *,
        show: bool = True,
        block: bool | None = None,
        rng: np.random.Generator | None = None,
        synchronous_initial: bool | None = None,
    ) -> object:
        """Evaluate projections synchronously and record a controller without a window.

        Use the console's bound domain, session, and generator to compute real projection samples.
        Return show/close methods that record lifecycle actions. This isolates startup inputs and
        reproducible sampling from graphical display and background job scheduling.
        """
        captured.update(domain=domain, session=session, rng=rng)
        assert session is not None
        assert rng is not None
        projections = session.evaluate_projections(rng=rng)
        captured["projection_samples"] = projections[0].samples.copy()

        class Controller:
            """Capture console creation and closure without opening a window."""

            def show(self, *, block: bool | None = None) -> None:
                """Record the console's request to show its constructed controller."""
                captured["shown"] = True

            def close(self, *, wait: bool | None = None) -> None:
                """Record the console's final release of its controller."""
                captured["closed"] = True

        return Controller()

    modules = {
        "openpyxl": openpyxl_module,
        "xray_command_line_model": model_module,
    }
    with patch.dict(sys.modules, modules), patch("designopt.xray.gui.create_xray_gui", _record):
        arguments = [str(filename), "--evaluator", "xray_command_line_model:model", "--seed", "7"]
        status = main(arguments)
        first_samples = np.asarray(captured["projection_samples"]).copy()
        assert main(arguments) == 0
        assert_allclose(captured["projection_samples"], first_samples, atol=1e-12, rtol=1e-12)
        assert main([*arguments[:-1], "8"]) == 0
        assert not np.allclose(
            captured["projection_samples"], first_samples, atol=1e-12, rtol=1e-12
        )

    assert status == 0
    assert isinstance(captured["domain"], XRayDomain)
    assert captured["domain"].evaluator is model_module.model  # type: ignore[union-attr]
    assert isinstance(captured["session"], XRaySession)
    assert captured["shown"] and captured["closed"]
    assert isinstance(captured["rng"], np.random.Generator)


@pytest.mark.parametrize(
    ("reference", "token"),
    [("math", "MODULE:ATTRIBUTE"), ("math:absent", "absent"), ("math:pi", "neither callable")],
)
def test_command_line_rejects_invalid_evaluator_references_before_reading_the_workbook(
    tmp_path: Path, reference: str, token: str
) -> None:
    """The standard-library module math has no attribute absent, and math.pi is a number.

    A valid reference would reach the absent workbook and raise FileNotFoundError instead.
    """
    with pytest.raises(ValueError, match=token):
        main([str(tmp_path / "unread.xlsx"), "--evaluator", reference])
