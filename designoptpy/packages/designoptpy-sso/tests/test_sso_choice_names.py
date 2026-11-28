# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that SSO option records apply the choice-name rule to their enumerated options.

The rule of :mod:`designoptpy.core.choices` folds ASCII letter case and reads ``_`` as ``-``.
The records convert a text to the enumeration member, the canonical choice.
"""

from __future__ import annotations

import pytest

from designoptpy.core import RequirementSpace
from designoptpy.sso import BoxSsoOptions, LeannessPolicy, TrimmingPasses


def test_box_options_convert_choice_texts_to_canonical_members() -> None:
    """Text in another letter case or with ``_`` selects the enumeration member.

    No inputs.

    Returns
    -------
    None
        No value.

    Notes
    -----
    ``"FULL"``, ``"OMEGA1"``, and ``"End_Only"`` have the choice keys of ``"full"``,
    ``"Omega1"``, and ``"end-only"``. A near miss fails with the canonical values, and a
    value that is not text keeps its ``TypeError``.

    Regression: SSO records compared the text exactly, so a table or a call with another
    spelling failed although DesignOptRs accepted it.
    """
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
