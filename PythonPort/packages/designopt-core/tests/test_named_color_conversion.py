"""Check named colors, hexadecimal decoding, and mixed color inputs.

Literal red, green, and blue (RGB) values verify the public named-color palette.
Separate cases check Matplotlib fallback names.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.plotting.colors import convert_color_name_or_hexcode_to_rgb


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        # The toolbox's named-color palette defines these colors independently of
        # Cascading Style Sheets (CSS).
        ("green", (0.0, 1.0, 0.0)),
        ("brown", (0.6, 0.4, 0.2)),
        ("salmon", (1.0, 0.55, 0.41)),
        # Basic and extended names use the same normalized RGB output convention.
        ("red", (1.0, 0.0, 0.0)),
        ("orange", (1.0, 0.65, 0.0)),
        ("indigo", (0.29, 0.0, 0.51)),
        ("lime", (0.0, 1.0, 0.0)),
    ],
)
def test_named_colors_resolve_to_the_public_palette(
    name: str, expected: tuple[float, float, float]
) -> None:
    """Resolve public names to normalized red, green, and blue (RGB) channels."""

    result = convert_color_name_or_hexcode_to_rgb(name)
    assert_allclose(result, np.asarray([expected]))


def test_named_colors_are_case_insensitive() -> None:
    """Resolve names without case sensitivity."""

    assert_allclose(
        convert_color_name_or_hexcode_to_rgb("GREEN"),
        convert_color_name_or_hexcode_to_rgb("green"),
    )


def test_unmapped_name_still_falls_back_to_matplotlib() -> None:
    """Resolve additional names through the Matplotlib color table."""

    # The additional color table defines chartreuse as RGB bytes (127, 255, 0).
    result = convert_color_name_or_hexcode_to_rgb("chartreuse")
    assert_allclose(result, np.asarray([[0.498039, 1.0, 0.0]]), atol=1e-5)


def test_hexcode_still_resolves_directly() -> None:
    """Decode hexadecimal strings without consulting the color-name table."""

    result = convert_color_name_or_hexcode_to_rgb("00FF00")
    assert_allclose(result, np.asarray([[0.0, 1.0, 0.0]]))


def test_sequence_of_names_and_hex_returns_one_rgb_row_per_color() -> None:
    """Resolve each sequence entry separately and return one color row per entry."""

    result = convert_color_name_or_hexcode_to_rgb(["green", "brown", "0000FF"])
    assert_allclose(
        result,
        np.asarray([[0.0, 1.0, 0.0], [0.6, 0.4, 0.2], [0.0, 0.0, 1.0]]),
    )
