"""Parse configuration values, read bounded workbooks, and archive run files.

Literal parsing treats input text as data and never executes it. File operations use explicit
resource limits and responsibility for creating and closing each file to control allocation,
output replacement, and cleanup.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.core.io.fields import extract_fields
from designopt.core.io.literals import SpreadsheetValue, parse_spreadsheet_value
from designopt.core.io.outputs import staged_output_files
from designopt.core.io.run_archive import (
    ConsoleLogging,
    ConsoleLoggingError,
    RunArchive,
    archive_files,
    create_run_directory,
    get_date_time,
    get_number_digits_integer,
    save_diary_files,
)
from designopt.core.io.workbooks import (
    WorkbookModelData,
    WorkbookReadLimits,
    WorksheetXMLInfo,
    iter_bounded_worksheet_rows,
    preflight_workbook_worksheets,
    read_workbook_model_data,
    validate_archive_members,
    validate_workbook_archive,
)

__all__: list[str] = [
    "ConsoleLogging",
    "ConsoleLoggingError",
    "RunArchive",
    "SpreadsheetValue",
    "WorkbookModelData",
    "WorkbookReadLimits",
    "WorksheetXMLInfo",
    "archive_files",
    "create_run_directory",
    "extract_fields",
    "get_date_time",
    "get_number_digits_integer",
    "iter_bounded_worksheet_rows",
    "parse_spreadsheet_value",
    "preflight_workbook_worksheets",
    "read_workbook_model_data",
    "save_diary_files",
    "staged_output_files",
    "validate_archive_members",
    "validate_workbook_archive",
]
