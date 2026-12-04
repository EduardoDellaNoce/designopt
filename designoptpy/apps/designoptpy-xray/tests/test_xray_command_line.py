# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the designoptpy-xray command line: workbook binding, evaluator import, and seeding."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose
from openpyxl import Workbook, load_workbook
from xray_domains import RadialDeficits

from designoptpy.sso.xray import XRayDomain, XRaySession
from designoptpy.xray.gui import main


def _write_workbook(path: Path) -> None:
    """Write a five-sheet Box X-Ray workbook with two variables and one quantity at path."""
    tables: dict[str, list[list[str | float | None]]] = {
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
            # RadialDeficits returns normalized deficits, so this limit does not convert them.
            ["q", "Q", "response", "N", None, 1, "too high", "red"],
        ],
        "Desired Plots": [["Design Variable x-axis", "Design Variable y-axis"], ["x", "y"]],
        "Other Options": [["Description", "Value"], ["number_samples_per_plot", 11]],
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
    """The console binds workbook, evaluator, and seed, and one seed repeats the samples."""

    model_module = ModuleType("xray_command_line_model")
    model_module.model = RadialDeficits()  # type: ignore[attr-defined]
    filename = tmp_path / "box.xlsx"
    _write_workbook(filename)
    captured: dict[
        str, XRayDomain | XRaySession | np.random.Generator | int | np.ndarray | None
    ] = {}

    class Controller:
        """Record console show and close calls without opening a window."""

        def show(self, *, block: bool | None = None) -> None:
            """Record that the console showed the controller."""
            captured["shown"] = True

        def close(self, *, wait: bool | None = None) -> None:
            """Record that the console closed the controller."""
            captured["closed"] = True

    def _record(
        domain: XRayDomain,
        session: XRaySession | None = None,
        *,
        show: bool = True,
        block: bool | None = None,
        rng: np.random.Generator | int | None = None,
        synchronous_initial: bool | None = None,
    ) -> Controller:
        """Record the console inputs and evaluate the projections without a window."""
        captured.update(domain=domain, session=session, rng=rng)
        assert session is not None
        assert rng is not None
        projections = session.evaluate_projections(rng=rng)
        captured["projection_samples"] = projections[0].samples.copy()

        return Controller()

    with (
        patch.dict(sys.modules, {"xray_command_line_model": model_module}),
        patch("designoptpy.xray.gui.create_xray_gui", _record),
    ):
        arguments = [str(filename), "--evaluator", "xray_command_line_model:model", "--seed", "7"]
        status = main(arguments)
        first_samples = np.asarray(captured["projection_samples"]).copy()
        assert main(arguments) == 0
        # Compare the session samples, not a particular sequence of random draws.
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


def test_command_line_opens_stored_workbook_without_evaluator(tmp_path: Path) -> None:
    """The console opens a workbook with stored rows and no evaluator."""
    filename = tmp_path / "stored.xlsx"
    _write_workbook(filename)
    with pytest.raises(SystemExit):
        main([str(filename)])
    workbook = load_workbook(filename)
    try:
        rows = workbook.create_sheet("Stored Samples")
        rows.append(["x", "y", "q"])
        rows.append([3, 0.1, 0.5])
        workbook.save(filename)
    finally:
        workbook.close()
    with patch("designoptpy.xray.gui.create_xray_gui") as create:
        assert main([str(filename)]) == 0
    domain, session = create.call_args.args
    assert domain.evaluator is None
    assert domain.sample_data is not None
    assert domain.sample_data.number_rows == 1
    assert session.domain is domain
    create.return_value.show.assert_called_once_with(block=True)
    create.return_value.close.assert_called_once_with(wait=False)


@pytest.mark.parametrize(
    ("reference", "token"),
    [("math", "MODULE:ATTRIBUTE"), ("math:absent", "absent"), ("math:pi", "neither callable")],
)
def test_command_line_rejects_invalid_evaluator_references_before_reading_the_workbook(
    tmp_path: Path, reference: str, token: str
) -> None:
    """An invalid evaluator reference fails before the console reads the workbook."""
    # A valid reference would reach the absent workbook and raise FileNotFoundError instead.
    with pytest.raises(ValueError, match=token):
        main([str(tmp_path / "unread.xlsx"), "--evaluator", reference])


def test_importing_the_entry_module_does_not_run_the_command_line() -> None:
    """Importing designoptpy.xray.__main__, as doctest collection does, does not call main."""
    calls: list[str] = []
    package = importlib.import_module("designoptpy.xray")
    previous = sys.modules.pop("designoptpy.xray.__main__", None)
    previous_attribute = package.__dict__.get("__main__")
    try:
        with patch("designoptpy.xray.gui.main", side_effect=lambda: calls.append("main")):
            importlib.import_module("designoptpy.xray.__main__")
    finally:
        # The import also binds the module on its package; restore both places.
        sys.modules.pop("designoptpy.xray.__main__", None)
        package.__dict__.pop("__main__", None)
        if previous is not None:
            sys.modules["designoptpy.xray.__main__"] = previous
        if previous_attribute is not None:
            package.__dict__["__main__"] = previous_attribute
    assert calls == []
