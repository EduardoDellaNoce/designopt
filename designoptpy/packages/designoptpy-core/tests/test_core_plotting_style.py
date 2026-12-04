# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the print widths and figure shapes of the shared figure style."""

from __future__ import annotations

import pytest

from designoptpy.core.plotting.style import GOLDEN_RATIO, figure_size, figure_style


def test_single_column_style_draws_at_print_size() -> None:
    """The single-column style is 3.4 inches wide with 9-point text; an unknown width fails."""
    full = figure_style()
    single = figure_style(column="single")
    assert full["figure.figsize"] == (6.4, pytest.approx(3.955417528))
    assert full["font.size"] == 12.0
    # Both sizes are golden landscapes: 6.4 / 1.618 = 3.955 and 3.4 / 1.618 = 2.101 inches.
    assert single["figure.figsize"] == (3.4, pytest.approx(2.101315562))
    # A 6.4-inch figure with 12-point text shows about 6.4-point text in one column.
    assert single["font.size"] == pytest.approx(9.0)
    assert single["lines.linewidth"] == pytest.approx(0.85 * 1.8)
    with pytest.raises(ValueError, match="column"):
        figure_style(column="half")  # type: ignore[arg-type]


@pytest.mark.parametrize("column", ["full", "single"])
def test_figure_shapes_have_the_golden_and_square_ratios(column: str) -> None:
    """The three figure shapes have the golden or square side ratio and their size limits."""
    width = {"full": 6.4, "single": 3.4}[column]
    landscape = figure_size("landscape", column)
    square = figure_size("square", column)
    portrait = figure_size("portrait", column)
    assert pytest.approx(1.6180339887, abs=1e-10) == GOLDEN_RATIO
    assert landscape[0] == width
    assert landscape[0] / landscape[1] == pytest.approx(GOLDEN_RATIO, rel=1e-12)
    assert square == (min(width, 4.8), min(width, 4.8))
    assert portrait[1] / portrait[0] == pytest.approx(GOLDEN_RATIO, rel=1e-12)
    assert portrait[1] <= 8.5 + 1e-12
    # At full width the 8.5-inch height limit gives 8.5 / 1.618 = 5.253 inches wide.
    # At one column, 3.4 * 1.618 = 5.501 inches is below the limit.
    expected_portrait = (5.253288904, 8.5) if column == "full" else (3.4, 5.501315562)
    assert portrait == pytest.approx(expected_portrait)
    # Shape names ignore letter case.
    assert figure_size("Square", column) == square
    with pytest.raises(ValueError, match="shape must be one of 'landscape', 'square', 'portrait'"):
        figure_size("wide", column)
