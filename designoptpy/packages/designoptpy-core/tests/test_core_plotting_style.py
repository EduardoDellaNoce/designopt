# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the print widths, figure shapes, and text colors of the shared figure style."""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import pytest

from designoptpy.core.plotting.style import (
    GOLDEN_RATIO,
    ISO_RATIO,
    SHAPE_RATIOS,
    figure_size,
    figure_style,
    nearest_shape_size,
    text_color,
    text_size,
)


def test_single_column_style_draws_at_print_size() -> None:
    """The single-column style is 3.4 inches wide with 8-point text; an unknown width fails."""
    full = figure_style()
    single = figure_style(column="single")
    assert full["figure.figsize"] == (6.4, pytest.approx(3.955417528))
    assert full["font.size"] == 10.0
    # Both sizes are golden landscapes: 6.4 / 1.618 = 3.955 and 3.4 / 1.618 = 2.101 inches.
    assert single["figure.figsize"] == (3.4, pytest.approx(2.101315562))
    # One factor, 0.8, scales text, data lines, and markers; spines keep their width.
    assert single["font.size"] == pytest.approx(8.0)
    assert single["lines.linewidth"] == pytest.approx(0.8 * 1.5)
    assert single["axes.linewidth"] == full["axes.linewidth"]
    with pytest.raises(ValueError, match="column"):
        figure_style(column="half")  # type: ignore[arg-type]


def test_titles_are_never_smaller_than_axis_labels() -> None:
    """Panel and figure titles are at least as large as axis labels, at both print widths."""
    for column in ("full", "single"):
        settings = figure_style(column=column)
        with plt.rc_context(settings):
            assert text_size("panel_title") == settings["axes.titlesize"]
            assert text_size("panel_title") >= text_size("axis_label") > text_size("tick")
            assert text_size("figure_title") > text_size("panel_title")
            assert text_size("note") == settings["legend.fontsize"]


def test_micro_prefix_draws_from_the_fallback_font_without_a_missing_glyph() -> None:
    """Plain text "\u03bcs" draws in the figure style without a missing-glyph warning."""
    with warnings.catch_warnings(), plt.rc_context(figure_style()):
        warnings.simplefilter("error")
        figure = plt.figure()
        try:
            figure.text(0.5, 0.5, "time (\u03bcs)")
            figure.canvas.draw()
        finally:
            plt.close(figure)


@pytest.mark.parametrize("column", ["full", "single"])
def test_figure_shapes_have_their_side_ratios_and_size_limits(column: str) -> None:
    """Each figure shape has its side ratio, the column width, and the size limits."""
    width = {"full": 6.4, "single": 3.4}[column]
    assert pytest.approx(1.6180339887, abs=1e-10) == GOLDEN_RATIO
    assert pytest.approx(1.4142135624, abs=1e-10) == ISO_RATIO
    for shape in ("golden_landscape", "iso_landscape"):
        landscape = figure_size(shape, column)
        assert landscape[0] == width
        assert landscape[0] / landscape[1] == pytest.approx(SHAPE_RATIOS[shape], rel=1e-12)
    assert figure_size("square", column) == (min(width, 4.8), min(width, 4.8))
    for shape in ("iso_portrait", "golden_portrait", "double_portrait"):
        portrait = figure_size(shape, column)
        assert portrait[0] / portrait[1] == pytest.approx(SHAPE_RATIOS[shape], rel=1e-12)
        assert portrait[0] <= width + 1e-12
        assert portrait[1] <= 8.5 + 1e-12
    # At full width the 8.5-inch limit sets the height; at one column, the width.
    expected_portrait = (5.253288904, 8.5) if column == "full" else (3.4, 5.501315562)
    assert figure_size("golden_portrait", column) == pytest.approx(expected_portrait)
    # A 2:1 figure is 3.2 inches high at full width. At one column it would be 1.7 inches
    # high, so it takes the golden size there.
    expected_double = (6.4, 3.2) if column == "full" else figure_size("golden_landscape", column)
    assert figure_size("double_landscape", column) == pytest.approx(expected_double)
    # Shape names ignore letter case.
    assert figure_size("Square", column) == figure_size("square", column)
    with pytest.raises(ValueError, match="shape must be one of 'double_landscape'"):
        figure_size("landscape", column)


@pytest.mark.parametrize(
    ("natural", "expected_ratio"),
    [
        ((6.4, 6.82), 1.0),
        ((6.4, 4.4), ISO_RATIO),
        ((7.2, 3.0), 2.0),
        ((6.4, 10.0), 1 / GOLDEN_RATIO),
    ],
)
def test_nearest_shape_size_keeps_the_width_and_takes_the_nearest_ratio(
    natural: tuple[float, float], expected_ratio: float
) -> None:
    """A content-driven size keeps its width and takes the nearest allowed side ratio."""
    width, height = nearest_shape_size(*natural)
    assert width == natural[0]
    assert width / height == pytest.approx(expected_ratio, rel=1e-12)


def test_nearest_shape_size_with_a_minimum_height_takes_a_shape_that_holds_it() -> None:
    """A minimum height excludes lower shapes; above sqrt(2) a figure is tall, locked panels not."""
    # 6.4 x 4.6 is nearest to the ISO shape (4.525 high), which is lower than 4.6.
    assert nearest_shape_size(6.4, 4.6, minimum_height=4.6) == pytest.approx((6.4, 6.4))
    assert nearest_shape_size(6.4, 4.6, minimum_height=0.0) == pytest.approx((6.4, 6.4 / ISO_RATIO))
    assert nearest_shape_size(6.4, 3.2, minimum_height=3.2) == pytest.approx((6.4, 3.2))
    # Above sqrt(2) widths a figure takes the golden portrait; only a minimum makes it taller.
    golden = GOLDEN_RATIO * 6.4
    assert nearest_shape_size(6.4, 9.3) == pytest.approx((6.4, golden))
    assert nearest_shape_size(6.4, 10.33, minimum_height=10.33) == pytest.approx((6.4, golden))
    assert nearest_shape_size(6.4, 14.0) == pytest.approx((6.4, golden))
    assert nearest_shape_size(6.4, 11.0, minimum_height=11.0) == (6.4, 11.0)
    # Locked panels never take a taller shape, and tighten to one at most 5 % lower.
    assert nearest_shape_size(6.4, 8.2, locked_aspect=True) == (6.4, 8.2)
    assert nearest_shape_size(6.4, 9.4, locked_aspect=True) == pytest.approx((6.4, 6.4 * ISO_RATIO))


def test_text_color_keeps_dark_colors_and_darkens_light_ones_to_text_contrast() -> None:
    """A color with 4.5:1 contrast on white stays; a lighter one is scaled down until it has it."""
    assert text_color("#4477aa") == "#4477aa"
    assert text_color((0.0, 0.0, 0.0)) == "#000000"
    # Cyan (1.8:1) and its 0.7 outline shade (3.7:1) keep their hue and reach at least 4.5:1.
    assert text_color("#66ccee") == "#3c788c"
    assert text_color("#478fa7") == "#397387"
