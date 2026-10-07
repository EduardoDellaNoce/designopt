"""Check archive metadata limits shared by workbook readers.

Use controlled ZIP entries to test duplicates, encryption, expanded sizes, and compression.
Also check explicit member-count limits.
These metadata checks reject unsafe archives before readers expand workbook data.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from zipfile import ZipInfo

import pytest

from designopt.core.io import WorkbookReadLimits, validate_archive_members
from designopt.sso.xray import XRayResourceLimits


@pytest.mark.parametrize("limits", [WorkbookReadLimits(), XRayResourceLimits()])
@pytest.mark.parametrize("problem", ["duplicate", "encrypted", "expanded", "compression"])
def test_archive_metadata_rejects_unsafe_entries(
    limits: WorkbookReadLimits | XRayResourceLimits,
    problem: str,
) -> None:
    """Verify that both workbook policies reject the same invalid archive metadata."""
    member = ZipInfo("xl/worksheets/sheet1.xml")
    member.file_size = 10
    member.compress_size = 10
    members = [member]
    if problem == "duplicate":
        members.append(ZipInfo(member.filename))
    elif problem == "encrypted":
        member.flag_bits = 1
    elif problem == "expanded":
        member.file_size = limits.maximum_archive_expanded_bytes + 1
        member.compress_size = member.file_size
    else:
        member.compress_size = 0
    with pytest.raises(ValueError, match=problem):
        validate_archive_members(members, limits)


def test_archive_member_count_is_bounded_before_processing_entries() -> None:
    """Verify that a small explicit member limit rejects an oversized metadata list."""
    with pytest.raises(ValueError, match="archive members"):
        validate_archive_members(
            [ZipInfo("a"), ZipInfo("b")], WorkbookReadLimits(maximum_archive_members=1)
        )


def test_archive_metadata_allows_empty_and_ordinary_members() -> None:
    """Verify that zero-byte entries and ordinary uncompressed data remain valid."""
    member = ZipInfo("xl/workbook.xml")
    member.file_size = 20
    member.compress_size = 20
    validate_archive_members([ZipInfo("empty"), member], WorkbookReadLimits())
