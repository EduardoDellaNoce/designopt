# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test that the X-Ray workbook archive limits reject unsafe ZIP entry metadata.

The X-Ray workbook reader passes its ``InputLimits`` to the shared core archive validator.
"""

from __future__ import annotations

from zipfile import ZipInfo

import pytest

from designoptpy.core import InputLimits
from designoptpy.core.io import validate_archive_members


@pytest.mark.parametrize("problem", ["duplicate", "encrypted", "expanded", "compression"])
def test_archive_metadata_rejects_unsafe_entries(problem: str) -> None:
    """Duplicate, encrypted, oversized, and extreme-ratio ZIP entries raise ``ValueError``."""
    limits = InputLimits()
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
        # Ten expanded bytes from zero compressed bytes give an unbounded compression ratio.
        member.compress_size = 0
    with pytest.raises(ValueError, match=problem):
        validate_archive_members(members, limits)
