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
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose
from openpyxl import Workbook
from xray_domains import RadialDeficits

from designopt.sso.xray import XRayDomain, XRaySession
from designopt.xray.gui import main


def _write_workbook(path: Path) -> None:
    """Write a real five-sheet Box X-Ray workbook with the schema column headings.

    The workbook defines two variables, one constant parameter, one quantity with the upper
    limit 1, one projection pair, and 11 samples per projection. The evaluator RadialDeficits
    returns normalized deficits, so the quantity limit does not convert its output.
    """
    tables: dict[str, list[list[object]]] = {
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
            ["x", "", "test", "m", 0, 10, 2, 8],
            ["y", "Y", "", "", -1, 1, -0.5, 0.5],
        ],
        "Constant Parameters": [
            ["Variable Name", "Display Name", "Description", "Unit", "Value"],
            ["p", "P", "constant", "s", 2.5],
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
            ["q", "Q", "response", "N", None, 1, "too high", "red"],
        ],
        "Desired Plots": [["Design Variable x-axis", "Design Variable y-axis"], ["x", "y"]],
        "Other Options": [["Description", "Value"], ["Number Of Samples Per Plot", 11]],
    }
    workbook = Workbook()
    try:
        workbook.remove(workbook.active)
        for title, rows in tables.items():
            sheet = workbook.create_sheet(title)
            for row in rows:
                sheet.append(row)
        workbook.save(path)
    finally:
        workbook.close()


def test_command_line_entry_point_binds_workbook_evaluator_and_seed(tmp_path: Path) -> None:
    """The console script binds its workbook and reproduces projections with the same seed.

    Compare public session samples across runs. The test does not require a particular sequence
    of random-generator draws or specific sampled coordinates.
    """

    model_module = ModuleType("xray_command_line_model")
    model_module.model = RadialDeficits()  # type: ignore[attr-defined]
    filename = tmp_path / "box.xlsx"
    _write_workbook(filename)
    captured: dict[str, object] = {}

    def _record(
        domain: XRayDomain,
        session: XRaySession | None = None,
        *,
        show: bool = True,
        block: bool | None = None,
        rng: np.random.Generator | int | None = None,
        synchronous_initial: bool | None = None,
    ) -> object:
        """Evaluate projections synchronously and record a controller without a window.

        Use the console's bound domain, session, and seed to compute real projection samples.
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

    with (
        patch.dict(sys.modules, {"xray_command_line_model": model_module}),
        patch("designopt.xray.gui.create_xray_gui", _record),
    ):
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
    assert captured["rng"] == 8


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
