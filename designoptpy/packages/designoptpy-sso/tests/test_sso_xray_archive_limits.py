# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that the X-Ray workbook reader's archive limits reject unsafe archive metadata.

The X-Ray workbook reader passes its ``InputLimits`` to the shared designoptpy.core archive
validator. Controlled ZIP entries exercise duplicate names, encryption, expanded size, and
compression ratio. These checks reject unsafe archives before a reader expands workbook data.
"""

from __future__ import annotations

from zipfile import ZipInfo

import pytest

from designoptpy.core import InputLimits
from designoptpy.core.io import validate_archive_members


@pytest.mark.parametrize("problem", ["duplicate", "encrypted", "expanded", "compression"])
def test_archive_metadata_rejects_unsafe_entries(problem: str) -> None:
    """Reject each controlled unsafe ZIP entry before expanding workbook data.

    Parameters
    ----------
    problem : str
        Unsafe archive-metadata case: duplicate, encrypted, expanded, or compression.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Archive metadata is checked before workbook members are expanded, limiting unsafe resource
    use.

    Regression: Reject duplicate, encrypted, oversized, and extreme-ratio workbook archive entries.
    """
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
        member.compress_size = 0
    with pytest.raises(ValueError, match=problem):
        validate_archive_members(members, limits)
