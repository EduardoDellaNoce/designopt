"""Tests of the fixed color-name table of convert_color_name_or_hexcode_to_rgb.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.plotting.colors import (
    _COLOR_NAME_TABLE,
    convert_color_name_or_hexcode_to_rgb,
)


def test_color_name_table_has_all_forty_names() -> None:
    """The pinned table holds all 40 fixed color names."""

    assert len(_COLOR_NAME_TABLE) == 40


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        # Names that diverge from matplotlib's CSS-derived table (audit-verified).
        ("green", (0.0, 1.0, 0.0)),
        ("brown", (0.6, 0.4, 0.2)),
        ("salmon", (1.0, 0.55, 0.41)),
        # A few more entries pinned directly from the fixed name table for
        # extra coverage, including ones that happen to agree with CSS.
        ("red", (1.0, 0.0, 0.0)),
        ("orange", (1.0, 0.65, 0.0)),
        ("indigo", (0.29, 0.0, 0.51)),
        ("lime", (0.0, 1.0, 0.0)),
    ],
)
def test_table_names_that_differ_from_css_resolve_to_table_rgb(
    name: str, expected: tuple[float, float, float]
) -> None:
    """Fixed-table names resolve to the table RGB, not matplotlib's CSS RGB."""

    result = convert_color_name_or_hexcode_to_rgb(name)
    assert_allclose(result, np.asarray([expected]))


def test_table_names_are_case_insensitive() -> None:
    """Lookup is case-insensitive."""

    assert_allclose(
        convert_color_name_or_hexcode_to_rgb("GREEN"),
        convert_color_name_or_hexcode_to_rgb("green"),
    )


def test_unmapped_name_still_falls_back_to_matplotlib() -> None:
    """Names outside the fixed table still resolve via matplotlib."""

    # 'chartreuse' is not in the fixed table; the conversion falls back to
    # matplotlib's CSS table.
    result = convert_color_name_or_hexcode_to_rgb("chartreuse")
    assert_allclose(result, np.asarray([[0.498039, 1.0, 0.0]]), atol=1e-5)


def test_hexcode_still_resolves_directly() -> None:
    """Hex strings bypass the name table entirely."""

    result = convert_color_name_or_hexcode_to_rgb("00FF00")
    assert_allclose(result, np.asarray([[0.0, 1.0, 0.0]]))


def test_sequence_of_names_mixes_table_names_and_hex() -> None:
    """A sequence input resolves each entry independently, row-per-entry."""

    result = convert_color_name_or_hexcode_to_rgb(["green", "brown", "0000FF"])
    assert_allclose(
        result,
        np.asarray([[0.0, 1.0, 0.0], [0.6, 0.4, 0.2], [0.0, 0.0, 1.0]]),
    )
