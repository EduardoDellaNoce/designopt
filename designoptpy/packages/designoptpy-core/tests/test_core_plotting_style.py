# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the print widths of the shared figure style."""

from __future__ import annotations

import pytest

from designoptpy.core.plotting.style import figure_style


def test_single_column_style_draws_at_print_size() -> None:
    """Check that the single-column style is 3.4 inches wide with 9-point text.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A figure for one column of a two-column paper is drawn at its print width, so its text
    keeps its size in print. An unknown width must fail instead of falling back silently.

    Regression: The single-column option must not keep the 6.4-inch size and 12-point text,
    which shrink to about 6.4 points when a paper scales the figure to one column.
    """
    full = figure_style()
    single = figure_style(column="single")
    assert full["figure.figsize"] == (6.4, 4.8)
    assert full["font.size"] == 12.0
    assert single["figure.figsize"] == (3.4, pytest.approx(2.55))
    assert single["font.size"] == pytest.approx(9.0)
    assert single["lines.linewidth"] == pytest.approx(0.85 * 1.8)
    with pytest.raises(ValueError, match="column"):
        figure_style(column="half")  # type: ignore[arg-type]
