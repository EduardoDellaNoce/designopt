# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the print widths of the shared figure style."""

from __future__ import annotations

import pytest

from designoptpy.core.plotting.style import GOLDEN_RATIO, figure_size, figure_style


def test_single_column_style_draws_at_print_size() -> None:
    """Check that the single-column style is 3.4 inches wide with 9-point text.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A figure for one column of a two-column paper is drawn at its print width, so its text
    keeps its size in print. Both default sizes are golden landscapes: the height is the
    width divided by the golden ratio, 3.955 inches at 6.4 inches and 2.101 inches at 3.4
    inches. An unknown width must fail instead of falling back silently.

    Regression: The single-column option must not keep the 6.4-inch size and 12-point text,
    which shrink to about 6.4 points when a paper scales the figure to one column.
    """
    full = figure_style()
    single = figure_style(column="single")
    assert full["figure.figsize"] == (6.4, pytest.approx(3.955417528))
    assert full["font.size"] == 12.0
    assert single["figure.figsize"] == (3.4, pytest.approx(2.101315562))
    assert single["font.size"] == pytest.approx(9.0)
    assert single["lines.linewidth"] == pytest.approx(0.85 * 1.8)
    with pytest.raises(ValueError, match="column"):
        figure_style(column="half")  # type: ignore[arg-type]


@pytest.mark.parametrize("column", ["full", "single"])
def test_figure_shapes_have_the_golden_and_square_ratios(column: str) -> None:
    """Check the side ratios and size limits of the three figure shapes.

    Parameters
    ----------
    column : str
        Print width, ``"full"`` (6.4 inches) or ``"single"`` (3.4 inches).

    Returns
    -------
    None
        No value.

    Notes
    -----
    A landscape is the golden ratio 1.6180339887 times wider than high at the column
    width. A square has equal sides of at most 4.8 inches. A portrait is the golden ratio
    times higher than wide and at most 8.5 inches high, so at the full width it is
    8.5 / 1.618 = 5.253 inches wide; at one column, 3.4 * 1.618 = 5.501 inches is below the
    limit. A shape name follows the choice-name rule, so ``"Square"`` selects the square,
    and an unknown shape fails with the valid names.

    Regression: A shape with a rounded or inverted ratio, or a portrait taller than a page,
    would give figures of a wrong aspect.
    """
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
    expected_portrait = (5.253288904, 8.5) if column == "full" else (3.4, 5.501315562)
    assert portrait == pytest.approx(expected_portrait)
    assert figure_size("Square", column) == square
    with pytest.raises(ValueError, match="shape must be one of 'landscape', 'square', 'portrait'"):
        figure_size("wide", column)
