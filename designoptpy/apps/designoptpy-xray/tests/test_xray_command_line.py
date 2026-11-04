# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the designoptpy-xray command line: workbook binding, evaluator import, and seeding.

The command reads a workbook and opens the window. Model sessions import the evaluator named
by MODULE:ATTRIBUTE. Stored-data sessions need no evaluator. A seed reproduces projection
samples. An invalid evaluator reference fails before the workbook is read.
"""

from __future__ import annotations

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
    """Write a real five-sheet Box X-Ray workbook with the schema column headings.

    Parameters
    ----------
    path : Path
        Controlled script or output-file path used by this helper.

    Returns
    -------
    None
        No value is returned. A workbook is saved at path and its handle is closed.

    Notes
    -----
    The workbook defines two variables, one constant parameter, one quantity with the upper
    limit 1, one projection pair, and 11 samples per projection. The evaluator
    RadialDeficits returns normalized deficits, so the quantity limit does not convert its
    output.

    The fixture defines two variables, one parameter, one quantity, one pair, and eleven
    samples.
    """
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

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Compare public session samples across runs. The test does not require a particular
    sequence of random-generator draws or specific sampled coordinates.

    Regression: console startup losing workbook, evaluator, seed, or lifecycle binding.
    """

    model_module = ModuleType("xray_command_line_model")
    model_module.model = RadialDeficits()  # type: ignore[attr-defined]
    filename = tmp_path / "box.xlsx"
    _write_workbook(filename)
    captured: dict[
        str, XRayDomain | XRaySession | np.random.Generator | int | np.ndarray | None
    ] = {}

    class Controller:
        """Capture console creation and closure without opening a window."""

        def show(self, *, block: bool | None = None) -> None:
            """Record the console's request to show its constructed controller.

            Parameters
            ----------
            block : bool | None, optional
                Optional display blocking request accepted by the controlled show interface
                and otherwise unused.

            Returns
            -------
            None
                No value is returned. The captured shown flag becomes true.

            Notes
            -----
            No display opens because this controlled controller isolates console lifecycle
            calls.
            """
            captured["shown"] = True

        def close(self, *, wait: bool | None = None) -> None:
            """Record the console's final release of its controller.

            Parameters
            ----------
            wait : bool | None, optional
                Optional close waiting policy accepted by the controlled controller and
                otherwise unused.

            Returns
            -------
            None
                No value is returned. The captured closed flag becomes true.

            Notes
            -----
            The wait option is accepted to preserve the real controller's close-call
            contract.
            """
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
        """Evaluate projections synchronously and record a controller without a window.

        Parameters
        ----------
        domain : XRayDomain
            Parsed workbook domain bound to the injected console evaluator.
        session : XRaySession | None, optional
            Parsed session bound to domain; the controlled console call must provide a
            non-None instance.
        show : bool, optional
            Accepted factory display option; this controlled callback never opens a window.
        block : bool | None, optional
            Optional display blocking request accepted by the controlled show interface and
            otherwise unused.
        rng : np.random.Generator | int | None, optional
            Non-None random generator or integer seed forwarded to the parsed session's real
            projection evaluation.
        synchronous_initial : bool | None, optional
            Accepted startup scheduling option; this fixture always evaluates synchronously.

        Returns
        -------
        Controller
            A controlled Controller with show and close methods that record lifecycle
            actions.

        Notes
        -----
        The function uses the console's bound domain, session, and seed to compute real
        projection samples. It returns a controller whose show and close methods record
        lifecycle actions. This isolates startup inputs and reproducible sampling from
        graphical display and background job scheduling.

        Real session evaluation uses the supplied seed; display and worker scheduling are
        intentionally absent.
        """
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
    """The console accepts stored rows without importing a model.

    ``tmp_path`` owns the workbook. The test returns None. This regression protects the
    stored-data entry point while avoiding a visible window.
    """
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
    """Reject invalid evaluator references before attempting workbook input.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    reference : str
        Invalid evaluator import reference: missing separator, missing attribute, or a
        noncallable number.
    token : str
        Expected identifying text in the input-specific error message.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The standard-library module math has no attribute absent, and math.pi is a number.

    A valid reference would reach the absent workbook and raise FileNotFoundError instead.

    Regression: invalid evaluator references being hidden by unrelated workbook-read failures.
    """
    with pytest.raises(ValueError, match=token):
        main([str(tmp_path / "unread.xlsx"), "--evaluator", reference])
