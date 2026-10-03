"""Check shared resource limits and file-ingestion adapters.

Exact work estimates and small archive fixtures verify rejection before expensive parsing
or allocation. A fixture supplies the files and inputs that establish controlled test conditions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from designopt.core.io import WorkbookReadLimits, parse_spreadsheet_value
from designopt.core.io.workbooks import validate_workbook_archive
from designopt.core.resources import ResourceBudgetPolicy


def test_resource_policy_validates_and_enforces_exact_estimates() -> None:
    """Reject invalid resource-policy fields and work estimates above the configured limits."""

    policy = ResourceBudgetPolicy(maximum_memory_estimate_bytes=1_000)
    assert policy.estimate_allocation(5, 10, item_size=4, copies=2) == 400
    with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
        policy.estimate_allocation(20, 20, item_size=4)
    with pytest.raises(TypeError, match="maximum_rows"):
        replace(policy, maximum_rows=True)
    with pytest.raises(ValueError, match="maximum_wall_time_seconds"):
        replace(policy, maximum_wall_time_seconds=float("inf"))
    with pytest.raises(ValueError, match="unknown resource limit"):
        policy.require_at_most(1, "missing", "probe")
    values = policy.as_mapping()
    assert values["maximum_rows"] == policy.maximum_rows
    with pytest.raises(TypeError):
        values["maximum_rows"] = 1  # type: ignore[index]


def test_shared_policy_adapts_to_workbooks_and_tightens_literals() -> None:
    """Narrow readers consume the same explicit policy without global state."""

    policy = ResourceBudgetPolicy(
        maximum_file_bytes=123,
        maximum_rows=12,
        maximum_columns=3,
        maximum_cells=24,
        maximum_string_length=4,
        maximum_literal_depth=2,
        maximum_literal_elements=3,
    )
    workbook = WorkbookReadLimits.from_policy(policy)
    assert workbook.maximum_file_bytes == 123
    assert workbook.maximum_rows == 12
    assert workbook.maximum_columns == 3
    with pytest.raises(ValueError, match="spreadsheet text"):
        parse_spreadsheet_value("12345", resource_policy=policy)
    element_policy = replace(policy, maximum_string_length=100)
    with pytest.raises(ValueError, match="literal"):
        parse_spreadsheet_value("[1 2; 3 4]", resource_policy=element_policy)


def test_workbook_zip_preflight_rejects_members_and_expansion(tmp_path: Path) -> None:
    """Generic workbook ingestion rejects ZIP work before OpenPyXL parsing."""

    workbook = tmp_path / "workbook.xlsx"
    with ZipFile(workbook, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("first.xml", "x")
        archive.writestr("second.xml", "y")
    with pytest.raises(ValueError, match="archive members"):
        validate_workbook_archive(workbook, WorkbookReadLimits(maximum_archive_members=1))

    duplicate = tmp_path / "duplicate.xlsx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with ZipFile(duplicate, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("same.xml", "x")
            archive.writestr("same.xml", "y")
    with pytest.raises(ValueError, match="duplicate archive members"):
        validate_workbook_archive(duplicate, WorkbookReadLimits())

    compressed = tmp_path / "compressed.xlsx"
    with ZipFile(compressed, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("large.xml", b"0" * 20_000)
    with pytest.raises(ValueError, match="compression ratio"):
        validate_workbook_archive(
            compressed,
            WorkbookReadLimits(maximum_archive_compression_ratio=2.0),
        )
    with pytest.raises(ValueError, match="expanded bytes"):
        validate_workbook_archive(
            compressed,
            WorkbookReadLimits(maximum_archive_expanded_bytes=10_000),
        )
