# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Read paired design and measure data from a one-sheet and a two-sheet workbook.

Model data pair each design (one row of design-variable values) with its measures (the
responses of that design). A surrogate model learns from these pairs. Spreadsheet files store
such data in two common layouts, and
:func:`designoptpy.core.io.read_workbook_model_data` reads both:

- One sheet. Designs and measures share one worksheet. ``quantity_columns`` names the measure
  columns; every other column is a design variable. The indices are zero-based: index 0 is the
  first column. In the bundled one-sheet workbook, ``quantity_columns=(3, 4)`` selects the
  fourth and fifth columns.
- Two sheets. The first worksheet holds the designs, and the second worksheet holds the
  measures, row by row. The reader ignores ``quantity_columns`` in this layout.

The header choice ``has_header`` is required. With ``has_header=True``, the first row of each
sheet holds the column names. With ``has_header=False``, every row is data, and the reader
names the columns ``Column1``, ``Column2``, and so on, in the order of the sheet.

The lesson reads the two bundled workbooks in ``data/model_data_workbooks``. Both hold the same
five synthetic observations of three design variables and two measures. The one-sheet file
has a header row; the two-sheet file has none. A third read takes the one-sheet file with the
wrong header choice, ``has_header=False``.

Row diagnostics. The reader converts every cell to a number. An empty or unparseable cell
becomes NaN (not a number). Five properties of the returned
:class:`~designoptpy.core.io.WorkbookModelData` report the data rows that hold a nonfinite
value (NaN or an infinity):

- ``invalid_design_rows`` and ``invalid_measure_rows``: the rows with at least one nonfinite
  design or measure value;
- ``complete_rows``: the rows that are finite in every column;
- ``invalid_design_rows_by_column`` and ``invalid_measure_rows_by_column``: one list of
  nonfinite rows for each column.

Each list holds zero-based data-row indices. Data row 0 is the first row after the header row,
or the first row of the sheet when there is no header.

Theory. A header row and a data row cannot be told apart in general: a header can hold
numbers, and a data row can hold text. So the reader does not guess, and the caller states
the header choice. The two layouts select the measures in different ways: by column in one
sheet, by worksheet in two sheets. A model fit uses only the complete rows, because one
nonfinite value leaves a design or its response undefined. This rule is complete-case
filtering. The diagnostics therefore show, before any fit, which rows a fit will use and which
cells made the other rows invalid. The third read shows this: the header text becomes data
row 0, which holds no number, so the diagnostics flag row 0 and a fit would drop it.

A call of :func:`run`, and also direct execution, prints the three reads: the file and the
call choices, the column names, the design and measure matrices, and the five diagnostics.
It records this console output in a new ``RESULTS/surrogate_workbook_layouts/<timestamp>``
folder below the current folder. ``results_folder=None``, or the script option ``--no-save``,
writes no file. The lesson draws no figure and draws no random number.
"""

from __future__ import annotations

import argparse
import logging
import textwrap
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from designoptpy.core.arrays import ImmutableArrayRecord
from designoptpy.core.io import RunArchive, WorkbookModelData, read_workbook_model_data

DATA_FOLDER: Final[Path] = Path(__file__).resolve().parent / "data" / "model_data_workbooks"
"""Folder of the two bundled model-data workbooks, resolved relative to this module."""


@dataclass(frozen=True, slots=True, eq=False)
class WorkbookLayoutsResult(ImmutableArrayRecord):
    """Store the three workbook reads of the lesson.

    Attributes
    ----------
    one_sheet : WorkbookModelData
        The one-sheet workbook read with a header row and the measures in the zero-based
        columns 3 and 4. Design shape ``(5, 3)``, measure shape ``(5, 2)``, names
        ``DV1, DV2, DV3`` and ``QOI1, QOI2``, and no invalid row.
    two_sheets : WorkbookModelData
        The two-sheet workbook read without a header row: designs from the first sheet,
        measures from the second. The matrices equal those of ``one_sheet``. The names are
        the defaults ``Column1, Column2, Column3`` and ``Column1, Column2``.
    header_read_as_data : WorkbookModelData
        The one-sheet workbook read with ``has_header=False``. The header row becomes data
        row 0, which holds only NaN. Design shape ``(6, 3)``, measure shape ``(6, 2)``,
        ``invalid_design_rows == [0]``, ``invalid_measure_rows == [0]``, and
        ``complete_rows == [1, 2, 3, 4, 5]``.
    """

    one_sheet: WorkbookModelData
    two_sheets: WorkbookModelData
    header_read_as_data: WorkbookModelData


def _print_read(title: str, data: WorkbookModelData) -> None:
    """Print the names, matrices, and row diagnostics of one workbook read.

    Parameters
    ----------
    title : str
        First line of the block: the file and the call choices of the read.
    data : WorkbookModelData
        Result of :func:`designoptpy.core.io.read_workbook_model_data`.

    Returns
    -------
    None
        The function prints and returns nothing.

    Notes
    -----
    The row lists are zero-based data-row indices. The per-column lists follow the order of
    the column names.
    """
    print(title, flush=True)
    print(f"  design names:  {', '.join(data.design_variable_names)}", flush=True)
    print(f"  measure names: {', '.join(data.measure_names)}", flush=True)
    print("  design matrix:", flush=True)
    print(textwrap.indent(str(data.design_samples), "    "), flush=True)
    print("  measure matrix:", flush=True)
    print(textwrap.indent(str(data.measure_samples), "    "), flush=True)
    print(f"  invalid design rows:  {data.invalid_design_rows.tolist()}", flush=True)
    print(f"  invalid measure rows: {data.invalid_measure_rows.tolist()}", flush=True)
    print(f"  complete rows:        {data.complete_rows.tolist()}", flush=True)
    print(
        "  invalid design rows by column:  "
        f"{[rows.tolist() for rows in data.invalid_design_rows_by_column]}",
        flush=True,
    )
    print(
        "  invalid measure rows by column: "
        f"{[rows.tolist() for rows in data.invalid_measure_rows_by_column]}",
        flush=True,
    )


def _call_text(file_name: str, quantity_columns: Sequence[int], has_header: bool) -> str:
    """Return the first line of a read block: the file name and the call choices.

    Parameters
    ----------
    file_name : str
        Name of the bundled workbook.
    quantity_columns : sequence of int
        Zero-based measure columns of the call; empty for the two-sheet layout.
    has_header : bool
        Header choice of the call.

    Returns
    -------
    str
        For example ``"model_data_one_sheet.xlsx, quantity_columns=(3, 4), has_header=True"``.
    """
    columns = f"quantity_columns={tuple(quantity_columns)}, " if quantity_columns else ""
    return f"{file_name}, {columns}has_header={has_header}"


def run(*, results_folder: str | Path | None = "RESULTS") -> WorkbookLayoutsResult:
    """Read the bundled workbooks in both layouts and with a wrong header choice, and print them.

    The function makes three reads with
    :func:`designoptpy.core.io.read_workbook_model_data`:

    1. the one-sheet workbook with ``quantity_columns=(3, 4)`` and ``has_header=True``;
    2. the two-sheet workbook with ``has_header=False``;
    3. the one-sheet workbook again with ``quantity_columns=(3, 4)`` and ``has_header=False``.

    For each read it prints the file and the call choices, the column names, the design and
    measure matrices, and the five row diagnostics. After the second read it prints whether
    both layouts give identical matrices. After the third read it explains the invalid row 0.

    Parameters
    ----------
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/surrogate_workbook_layouts/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call. None writes no file.

    Returns
    -------
    WorkbookLayoutsResult
        The three read records, in the order of the reads.

    Notes
    -----
    The reads are deterministic: the lesson draws no random number. The first two reads give
    equal design and measure matrices, because the two files hold the same five observations.
    Only the column names differ: the headerless sheets get the default names.
    """
    one_sheet_file = DATA_FOLDER / "model_data_one_sheet.xlsx"
    two_sheet_file = DATA_FOLDER / "model_data_two_sheets.xlsx"
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("surrogate_workbook_layouts", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)

        # One sheet with a header row: the zero-based columns 3 and 4 are the measures, and
        # the remaining columns 0 to 2 are the design variables.
        one_sheet = read_workbook_model_data(
            one_sheet_file, quantity_columns=(3, 4), has_header=True
        )
        _print_read(_call_text(one_sheet_file.name, (3, 4), True), one_sheet)

        # Two sheets without a header row: the first sheet holds the designs and the second
        # sheet the measures. quantity_columns is not used in this layout.
        two_sheets = read_workbook_model_data(two_sheet_file, has_header=False)
        _print_read(_call_text(two_sheet_file.name, (), False), two_sheets)
        identical = bool(
            np.array_equal(one_sheet.design_samples, two_sheets.design_samples)
            and np.array_equal(one_sheet.measure_samples, two_sheets.measure_samples)
        )
        print(f"Both layouts give identical design and measure matrices: {identical}", flush=True)

        # The wrong header choice: the header text becomes data row 0.
        header_read_as_data = read_workbook_model_data(
            one_sheet_file, quantity_columns=(3, 4), has_header=False
        )
        _print_read(_call_text(one_sheet_file.name, (3, 4), False), header_read_as_data)
        print(
            "The header row became data row 0, which holds no number, so its cells are NaN "
            "and complete-case fitting would drop that row.",
            flush=True,
        )
    return WorkbookLayoutsResult(one_sheet, two_sheets, header_read_as_data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Read the bundled one-sheet and two-sheet model-data workbooks and record the run "
            "below RESULTS in the current folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers. Display its INFO records.
    logging.basicConfig(level=logging.INFO)
    run(results_folder=None if arguments.no_save else "RESULTS")
