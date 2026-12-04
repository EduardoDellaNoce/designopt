# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the choice-name rule in the enumerated options of SSO option records."""

from __future__ import annotations

import pytest

from designoptpy.core import RequirementSpace
from designoptpy.sso import BoxSsoOptions, LeannessPolicy, TrimmingPasses


def test_box_options_convert_choice_texts_to_canonical_members() -> None:
    """Choice texts in any letter case or with ``_`` select the enumeration member."""
    options = BoxSsoOptions(
        trimming_passes="FULL",  # type: ignore[arg-type]
        requirement_space="OMEGA1",  # type: ignore[arg-type]
        apply_leanness="End_Only",  # type: ignore[arg-type]
    )
    assert options.trimming_passes is TrimmingPasses.FULL
    assert options.requirement_space is RequirementSpace.OMEGA_1
    assert options.apply_leanness is LeannessPolicy.END_ONLY
    with pytest.raises(ValueError, match="trimming_passes must be one of 'single', 'reduced'"):
        BoxSsoOptions(trimming_passes="fulll")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="trimming_passes must be a TrimmingPasses or its text"):
        BoxSsoOptions(trimming_passes=3)  # type: ignore[arg-type]
