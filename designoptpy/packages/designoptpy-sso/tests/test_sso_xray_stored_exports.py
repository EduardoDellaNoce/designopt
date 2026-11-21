# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect complete stored observations and their row identities in X-Ray exports.

The exports are the NPZ archive, which keeps every stored observation, and the Excel results
workbook, which writes the rows of the current projections.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from openpyxl import load_workbook

from designoptpy.core.geometry import Box
from designoptpy.sso import _xray_export
from designoptpy.sso.models import StoredProjectionEvaluation
from designoptpy.sso.xray import (
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRaySampleData,
    XRaySession,
)


def test_stored_archive_preserves_unplotted_rows_and_trim_evidence(tmp_path: Path) -> None:
    """Keep full input rows and trim facts without fabricating model evaluations.

    Parameters
    ----------
    tmp_path : Path
        Isolated directory for the archive. Pytest removes its test-owned files.

    Returns
    -------
    None
        Assertions protect pickle-free source arrays, panel row identity, and stored-only
        optimization records, including observations outside every current panel.
    """
    data = XRaySampleData(
        np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.2, 0.2, 0.2]]),
        np.array([[0.0], [2.0], [0.1]]),
        variable_names=("x", "y", "z"),
        quantity_names=("response",),
    )
    domain = XRayDomain.from_sample_data(
        data,
        quantity_upper=1.0,
        design_space=Box(np.zeros(3), np.ones(3)),
        solution_box=Box(np.full(3, 0.1), np.full(3, 0.3)),
        desired_pairs=((0, 1),),
    )
    session = XRaySession(domain)
    session.evaluate_projections()
    path = session.export_npz(tmp_path / "observations.npz")
    with np.load(path, allow_pickle=False) as archive:
        assert_array_equal(archive["stored_design_samples"], data.design_samples)
        assert_array_equal(archive["stored_performance_measures"], data.performance_measures)
        assert archive["stored_physical_measures"].shape == (3, 0)
        assert_array_equal(archive["projection_0_source_row_indices"], [2])
        record = json.loads(str(archive["session_record_json"]))
        assert record["source_mode"] == "stored"
        assert record["projection_work_plan"]["evaluation_count"] == 0

    session.optimize()
    session.evaluate_projections()
    path = session.export_npz(tmp_path / "trimmed.npz")
    with np.load(path, allow_pickle=False) as archive:
        completion = json.loads(str(archive["optimization_completion_json"]))
        assert completion["number_other_rows"] == 0
        assert "optimization_initial_rng_state_json" not in archive
        assert "optimization_number_iterations" not in archive


def test_stored_archive_writes_observations_once_and_panels_as_indices(tmp_path: Path) -> None:
    """Write the shared stored evaluation once and each stored panel as its row indices.

    Parameters
    ----------
    tmp_path : Path
        Isolated directory for the archive. Pytest removes its test-owned files.

    Returns
    -------
    None
        Assertions protect the version 3 archive layout and the panel rows that it encodes.

    Regression: a stored archive or panel that copies the rows of every observation per pair.

    Notes
    -----
    The box ``[0.1, 0.3]`` in every coordinate admits row 2 in every pair. Row 3 lies outside
    the box only in ``z``, so only the pairs that show ``z`` hold it. The two panels therefore
    hold different row sets, and each set read from the ``stored_<name>`` members by the
    panel indices must equal the labels and deficits of that panel.
    """
    data = XRaySampleData(
        np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.2, 0.2, 0.2], [0.2, 0.2, 0.9]]),
        np.array([[0.0], [2.0], [0.1], [1.5]]),
        variable_names=("x", "y", "z"),
        quantity_names=("response",),
    )
    domain = XRayDomain.from_sample_data(
        data,
        quantity_upper=1.0,
        design_space=Box(np.zeros(3), np.ones(3)),
        solution_box=Box(np.full(3, 0.1), np.full(3, 0.3)),
        desired_pairs=((0, 1), (0, 2)),
    )
    session = XRaySession(domain)
    panels = session.evaluate_projections()
    assert all(isinstance(panel, StoredProjectionEvaluation) for panel in panels)
    first, second = (panel for panel in panels if isinstance(panel, StoredProjectionEvaluation))
    assert first.rows is second.rows
    assert_array_equal(first.source_row_indices, [2])
    assert_array_equal(second.source_row_indices, [2, 3])
    assert_array_equal(second.samples, data.design_samples[[2, 3]])
    assert_array_equal(second.is_good, [True, False])
    path = session.export_npz(tmp_path / "observations.npz")
    with np.load(path, allow_pickle=False) as archive:
        record = json.loads(str(archive["session_record_json"]))
        assert record["schema"] == "designoptpy.xray.session.v3"
        assert archive["stored_is_good"].shape == (4,)
        for index, panel in enumerate(panels):
            assert f"projection_{index}_samples" not in archive
            rows = archive[f"projection_{index}_source_row_indices"]
            assert_array_equal(archive[f"projection_{index}_dimensions"], panel.dimensions)
            assert_array_equal(archive["stored_design_samples"][rows], panel.samples)
            assert_array_equal(archive["stored_is_good"][rows], panel.is_good)
            assert_array_equal(
                archive["stored_performance_deficit"][rows], panel.performance_deficit
            )


def _results_workbook_session() -> XRaySession:
    """Return the stored session of ``G050-results-workbook.json`` with computed projections.

    No inputs.

    Returns
    -------
    XRaySession
        Session with one current stored panel of the pair ``(0, 1)``.

    Notes
    -----
    The variables are ``x`` (unit ``m``) and ``=y``, which starts with a formula character,
    both over ``[0, 1]``. The quantity ``q`` (unit ``N``) has the upper limit 1, and the one
    physical measure has the limits ``(-inf, 0]``. The six stored rows are valid, bad,
    physically infeasible, rejected (a measure of ``+inf``), valid with a deficit of ``-inf``
    (a measure of ``-inf`` against the upper-only limit), and one row outside the design space,
    which the panel does not show.
    """
    data = XRaySampleData(
        np.array([[0.2, 0.2], [0.4, 0.4], [0.6, 0.6], [0.8, 0.8], [0.3, 0.7], [2.0, 0.5]]),
        np.array([[0.5], [2.0], [0.5], [np.inf], [-np.inf], [0.5]]),
        np.array([[-1.0], [-1.0], [1.0], [-1.0], [-1.0], [-1.0]]),
        variable_names=("x", "=y"),
        quantity_names=("q",),
    )
    domain = XRayDomain(
        variables=(
            DesignVariable("x", 0.0, 1.0, 0.0, 1.0, unit="m"),
            DesignVariable("=y", 0.0, 1.0, 0.0, 1.0),
        ),
        quantities_of_interest=(QuantityOfInterest("q", upper=1.0, unit="N"),),
        desired_pairs=((0, 1),),
        physical_upper=0.0,
        sample_data=data,
    )
    session = XRaySession(domain)
    session.evaluate_projections()
    return session


_LABELS = ("classification", "is_good_performance", "is_physically_feasible", "is_valid")
# The expected cells of G050-results-workbook.json; the reference vector is written from them.
_RESULTS_CELLS: tuple[tuple[object, ...], ...] = (
    (
        "projection",
        "x_variable",
        "y_variable",
        "x",
        "'=y",
        "measure_q",
        "deficit_q",
        *_LABELS,
        "model_rejected",
    ),
    (0, "x", "'=y", 0.2, 0.2, 0.5, -0.5, "Valid", True, True, True, False),
    (0, "x", "'=y", 0.4, 0.4, 2.0, 1.0, "Bad", False, True, False, False),
    (0, "x", "'=y", 0.6, 0.6, 0.5, -0.5, "PhysicallyInfeasible", True, False, False, False),
    (0, "x", "'=y", 0.8, 0.8, "inf", "inf", "Rejected", False, True, False, True),
    (0, "x", "'=y", 0.3, 0.7, "-inf", "-inf", "Valid", True, True, True, False),
)
_COLUMNS_CELLS: tuple[tuple[object, ...], ...] = (
    ("column", "kind", "source", "index", "unit"),
    ("projection", "projection", "projection", None, None),
    ("x_variable", "axis", "x_variable", None, None),
    ("y_variable", "axis", "y_variable", None, None),
    ("x", "design", "x", 0, "m"),
    ("'=y", "design", "'=y", 1, None),
    ("measure_q", "measure", "q", 0, "N"),
    ("deficit_q", "deficit", "q", 0, None),
    *((name, "label", name, None, None) for name in (*_LABELS, "model_rejected")),
)


def _sheet_cells(path: Path) -> dict[str, list[tuple[object, ...]]]:
    """Read every cell value of every sheet of a workbook.

    Parameters
    ----------
    path : Path
        Workbook file.

    Returns
    -------
    dict[str, list[tuple[object, ...]]]
        Rows of values of each sheet, keyed by its title, in sheet order. Every row spans the
        used columns of its sheet, with ``None`` for a blank cell.
    """
    workbook = load_workbook(path)
    try:
        return {
            sheet.title: [tuple(row) for row in sheet.iter_rows(values_only=True)]
            for sheet in workbook.worksheets
        }
    finally:
        workbook.close()


def _typed(cells: Sequence[tuple[object, ...]]) -> list[tuple[tuple[str, object], ...]]:
    """Pair each cell value with its type name, so ``True`` and ``1`` stay distinct.

    Parameters
    ----------
    cells : Sequence[tuple[object, ...]]
        Rows of cell values.

    Returns
    -------
    list[tuple[tuple[str, object], ...]]
        Rows of ``(kind, value)`` with the kinds ``bool``, ``number`` (as a float), ``text``,
        and ``blank``.
    """

    def kind(value: object) -> tuple[str, object]:
        """Return the kind and the comparable value of one cell value."""
        if value is None:
            return ("blank", None)
        if isinstance(value, bool):
            return ("bool", value)
        if isinstance(value, (int, float)):
            return ("number", float(value))
        return ("text", value)

    return [tuple(kind(value) for value in row) for row in cells]


def test_results_workbook_matches_the_reference_cells(tmp_path: Path) -> None:
    """The results workbook of the vector session holds exactly the contract cells.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbook.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The session of ``G050-results-workbook.json`` shows five of its six stored rows. The
    deficit is ``(q - 1) / 1``, so ``0.5`` gives ``-0.5`` and ``2`` gives ``1``. The ``+inf``
    measure is a model rejection and the ``-inf`` measure a satisfied requirement; both
    infinities are texts. The physical measure ``1`` lies above its limit 0. The heading and the
    axis name ``=y`` get the apostrophe. ``Columns`` gives the source quantity ``q`` of the
    measure and deficit columns and the units ``m`` and ``N``.

    Regression: a column, a value, a Boolean, or a nonfinite token differs from the contract.
    """
    path = _results_workbook_session().export_results_workbook(tmp_path / "results.xlsx")
    sheets = _sheet_cells(path)
    assert list(sheets) == ["Results", "Columns"]
    assert _typed(sheets["Results"]) == _typed(_RESULTS_CELLS)
    assert _typed(sheets["Columns"]) == _typed(_COLUMNS_CELLS)


def test_results_workbook_continues_rows_on_new_sheets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows beyond the per-sheet limit continue on numbered sheets with the header row.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbook.
    monkeypatch : pytest.MonkeyPatch
        Fixture that lowers the per-sheet row limit and restores it after the test.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With 2 data rows per sheet, the 5 shown rows fill ``Results`` and ``Results 2`` and leave
    one row for ``Results 3``. ``Columns`` stays the last sheet.

    Regression: rows beyond the grid limit are dropped.
    """
    monkeypatch.setattr(_xray_export, "_WORKSHEET_DATA_ROWS", 2)
    path = _results_workbook_session().export_results_workbook(tmp_path / "results.xlsx")
    sheets = _sheet_cells(path)
    assert list(sheets) == ["Results", "Results 2", "Results 3", "Columns"]
    results = [sheets[name] for name in ("Results", "Results 2", "Results 3")]
    assert [len(rows) for rows in results] == [3, 3, 2]
    assert all(rows[0] == _RESULTS_CELLS[0] for rows in results)
    data_rows = [row for rows in results for row in rows[1:]]
    assert _typed(data_rows) == _typed(_RESULTS_CELLS[1:])


def test_results_workbook_refuses_existing_stale_and_empty_sessions(tmp_path: Path) -> None:
    """The export refuses an existing file, stale projections, and a session without them.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the files.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An existing destination keeps its bytes. A bound edit after the computation makes the
    projection stale. A new session has no projections to write.

    Regression: an export replaces evidence or writes stale rows.
    """
    session = _results_workbook_session()
    existing = tmp_path / "existing.xlsx"
    existing.write_bytes(b"earlier evidence")
    with pytest.raises(FileExistsError):
        session.export_results_workbook(existing)
    assert existing.read_bytes() == b"earlier evidence"
    session.domain.set_solution_box(Box(np.array([0.1, 0.1]), np.array([0.9, 0.9])))
    with pytest.raises(ValueError, match="stale"):
        session.export_results_workbook(tmp_path / "stale.xlsx")
    assert not (tmp_path / "stale.xlsx").exists()
    with pytest.raises(RuntimeError, match="evaluated projections"):
        XRaySession(session.domain).export_results_workbook(tmp_path / "empty.xlsx")
    assert sorted(item.name for item in tmp_path.iterdir()) == ["existing.xlsx"]


def _named_variable_session(name: str, unit: str = "") -> XRaySession:
    """Return a computed stored session whose first variable has the given name and unit.

    Parameters
    ----------
    name : str
        Name of the first design variable. The second variable is ``y``.
    unit : str, default=""
        Unit of the first design variable.

    Returns
    -------
    XRaySession
        Session with one current stored panel of the pair ``(0, 1)`` and two shown rows.
    """
    data = XRaySampleData(
        np.array([[0.2, 0.2], [0.4, 0.4]]),
        np.array([[0.5], [2.0]]),
        variable_names=(name, "y"),
        quantity_names=("q",),
    )
    domain = XRayDomain(
        variables=(
            DesignVariable(name, 0.0, 1.0, 0.0, 1.0, unit=unit),
            DesignVariable("y", 0.0, 1.0, 0.0, 1.0),
        ),
        quantities_of_interest=(QuantityOfInterest("q", upper=1.0),),
        desired_pairs=((0, 1),),
        sample_data=data,
    )
    session = XRaySession(domain)
    session.evaluate_projections()
    return session


def test_results_workbook_keeps_names_that_equal_error_values_as_text(tmp_path: Path) -> None:
    """A name or unit that equals an Excel error value is a text cell, not an error cell.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the workbook.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The first variable is ``#N/A`` with the unit ``#DIV/0!``. Its name is the design heading
    ``D1``, the axis name ``B2`` of each row, and the ``column`` and ``source`` cells of
    ``Columns``; its unit is the ``unit`` cell. OpenPyXL reads back the type code of each
    cell: ``s`` is text and ``e`` is an error value.

    Regression: the writer lets OpenPyXL infer the type of a name, so ``#N/A`` becomes an
    error cell and the name is lost.
    """
    session = _named_variable_session("#N/A", unit="#DIV/0!")
    path = session.export_results_workbook(tmp_path / "results.xlsx")
    workbook = load_workbook(path)
    try:
        results = workbook["Results"]
        columns = workbook["Columns"]
        cells = (results["D1"], results["B2"], results["B3"], columns["A5"], columns["C5"])
        assert [(cell.value, cell.data_type) for cell in cells] == [("#N/A", "s")] * 5
        assert (columns["E5"].value, columns["E5"].data_type) == ("#DIV/0!", "s")
    finally:
        workbook.close()


@pytest.mark.parametrize(
    "name",
    ["v" * 32_768, "=" + "v" * 32_766],
    ids=["too-long", "too-long-with-apostrophe"],
)
def test_results_workbook_rejects_names_longer_than_a_text_cell(tmp_path: Path, name: str) -> None:
    """A name longer than 32,767 characters in its cell raises before anything is written.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that owns the destination.
    name : str
        Name of the first variable: 32,768 characters, or 32,767 characters that the
        apostrophe rule extends to 32,768 in the cell.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An XLSX text cell holds at most 32,767 characters, and OpenPyXL cuts a longer text
    without an error. The check applies to the text after the apostrophe rule.

    Regression: the export silently truncates a long name, so two distinct names can become
    one heading.
    """
    session = _named_variable_session(name)
    with pytest.raises(ValueError, match="at most 32,767 characters in a text cell"):
        session.export_results_workbook(tmp_path / "results.xlsx")
    assert list(tmp_path.iterdir()) == []
