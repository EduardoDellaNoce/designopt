"""Check that the core and X-Ray workbook policies reject the same unsafe archive metadata.

designopt.core validates workbook archive members against a limits object. designopt.sso passes
its X-Ray resource limits to the same validator. Controlled ZIP entries exercise duplicate
names, encryption, expanded size, and compression ratio. These checks reject unsafe archives
before a reader expands workbook data.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from zipfile import ZipInfo

import pytest

from designopt.core import InputLimits
from designopt.core.io import validate_archive_members
from designopt.sso import XRayResourceLimits


@pytest.mark.parametrize("limits", [InputLimits(), XRayResourceLimits()])
@pytest.mark.parametrize("problem", ["duplicate", "encrypted", "expanded", "compression"])
def test_archive_metadata_rejects_unsafe_entries(
    limits: InputLimits | XRayResourceLimits,
    problem: str,
) -> None:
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
