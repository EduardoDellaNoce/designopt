# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Parse configuration values, read bounded workbooks, archive run files, and save run results.

Literal parsing treats input text as data and never executes it. Readers of untrusted input
take one explicit ``designoptpy.core.InputLimits`` object. File operations own the creation and
closing of each file to control allocation, output replacement, and cleanup.
"""

from designoptpy.core.io.fields import extract_fields
from designoptpy.core.io.literals import SpreadsheetValue, parse_spreadsheet_value
from designoptpy.core.io.outputs import rename_staged, staged_output_files
from designoptpy.core.io.run_archive import (
    ConsoleLogging,
    ConsoleLoggingError,
    RunArchive,
    archive_files,
    create_run_directory,
    get_date_time,
    get_number_digits_integer,
    save_diary_files,
)
from designoptpy.core.io.run_results import (
    RUN_RESULTS_FILE,
    RUN_RESULTS_SCHEMA,
    RunResultsValue,
    read_run_results,
    write_run_results,
)
from designoptpy.core.io.workbooks import (
    OpenDocumentCell,
    OpenDocumentWorkbook,
    OpenDocumentWorksheet,
    WorkbookModelData,
    WorksheetXMLInfo,
    iter_bounded_worksheet_rows,
    load_opendocument_workbook,
    preflight_opendocument_worksheets,
    preflight_workbook_worksheets,
    read_workbook_model_data,
    validate_archive_members,
    validate_workbook_archive,
)

__all__: list[str] = [
    "RUN_RESULTS_FILE",
    "RUN_RESULTS_SCHEMA",
    "ConsoleLogging",
    "ConsoleLoggingError",
    "OpenDocumentCell",
    "OpenDocumentWorkbook",
    "OpenDocumentWorksheet",
    "RunArchive",
    "RunResultsValue",
    "SpreadsheetValue",
    "WorkbookModelData",
    "WorksheetXMLInfo",
    "archive_files",
    "create_run_directory",
    "extract_fields",
    "get_date_time",
    "get_number_digits_integer",
    "iter_bounded_worksheet_rows",
    "load_opendocument_workbook",
    "parse_spreadsheet_value",
    "preflight_opendocument_worksheets",
    "preflight_workbook_worksheets",
    "read_run_results",
    "read_workbook_model_data",
    "rename_staged",
    "save_diary_files",
    "staged_output_files",
    "validate_archive_members",
    "validate_workbook_archive",
    "write_run_results",
]
