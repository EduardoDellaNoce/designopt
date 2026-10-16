"""Check input-limit validation, literal tightening, and workbook archive admission.

Small archive fixtures verify rejection before expensive parsing or allocation. A fixture
supplies the files and inputs that establish controlled test conditions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from designopt.core import InputLimits
from designopt.core.io import parse_spreadsheet_value
from designopt.core.io.workbooks import validate_workbook_archive


def test_input_limits_reject_boolean_nonpositive_and_infinite_values() -> None:
    limits = InputLimits()
    with pytest.raises(TypeError, match="maximum_rows"):
        replace(limits, maximum_rows=True)
    with pytest.raises(ValueError, match="maximum_cells"):
        replace(limits, maximum_cells=0)
    with pytest.raises(ValueError, match="maximum_archive_compression_ratio"):
        replace(limits, maximum_archive_compression_ratio=float("inf"))


def test_input_limits_mapping_is_read_only() -> None:
    limits = InputLimits(maximum_rows=12)
    values = limits.as_mapping()
    assert values["maximum_rows"] == 12
    with pytest.raises(TypeError):
        values["maximum_rows"] = 1  # type: ignore[index]


def test_input_limits_tighten_literal_parser_limits() -> None:
    with pytest.raises(ValueError, match="spreadsheet text"):
        parse_spreadsheet_value("12345", limits=InputLimits(maximum_string_length=4))
    with pytest.raises(ValueError, match="literal"):
        parse_spreadsheet_value("[1 2; 3 4]", limits=InputLimits(maximum_literal_elements=3))


def test_workbook_zip_preflight_rejects_members_and_expansion(tmp_path: Path) -> None:
    """Generic workbook ingestion rejects ZIP work before OpenPyXL parsing."""

    workbook = tmp_path / "workbook.xlsx"
    with ZipFile(workbook, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("first.xml", "x")
        archive.writestr("second.xml", "y")
    with pytest.raises(ValueError, match="archive members"):
        validate_workbook_archive(workbook, InputLimits(maximum_archive_members=1))

    duplicate = tmp_path / "duplicate.xlsx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with ZipFile(duplicate, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("same.xml", "x")
            archive.writestr("same.xml", "y")
    with pytest.raises(ValueError, match="duplicate archive members"):
        validate_workbook_archive(duplicate, InputLimits())

    compressed = tmp_path / "compressed.xlsx"
    with ZipFile(compressed, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("large.xml", b"0" * 20_000)
    with pytest.raises(ValueError, match="compression ratio"):
        validate_workbook_archive(
            compressed,
            InputLimits(maximum_archive_compression_ratio=2.0),
        )
    with pytest.raises(ValueError, match="expanded bytes"):
        validate_workbook_archive(
            compressed,
            InputLimits(maximum_archive_expanded_bytes=10_000),
        )
