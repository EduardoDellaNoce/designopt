# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check X-Ray rendering: plot options, violation colors, render plans, and views.

Also check status-text wrapping, projection titles, and class-share cells.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from matplotlib.colors import to_rgba
from PIL import Image
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QWidget
from xray_domains import (
    RadialDeficits,
    constant_measure_domain,
    zero_measure_domain,
)

from designoptpy.core import DesignEvaluation
from designoptpy.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain
from designoptpy.xray import XRayRenderPolicy, create_xray_gui
from designoptpy.xray.gui import _axis_label, _cell_edges, _cell_index, wrap_text_to_limit


def test_wrap_text_to_limit_preserves_word_boundaries() -> None:
    """Status text wraps at spaces, keeps long words whole, and rejects invalid widths."""

    assert wrap_text_to_limit("alpha beta gamma", 10) == "alpha beta\ngamma"
    assert wrap_text_to_limit("short text", 20) == "short text"
    assert wrap_text_to_limit("", 5) == ""
    assert wrap_text_to_limit("encyclopedia x", 5) == "encyclopedia\nx"
    for invalid in (0, -1, 1.5, np.inf, np.nan, "five", True):
        with pytest.raises(ValueError):
            wrap_text_to_limit("text", invalid)  # type: ignore[arg-type]


def test_color_and_label_options_reach_rendered_artists() -> None:
    """Domain color and font options reach the drawn sample colors and axis labels."""
    domain = zero_measure_domain()
    domain.configure(plot_options_valid={"color": "red"}, axis_labels_options={"fontsize": 28})
    controller = create_xray_gui(domain, show=False)
    try:
        axis = next(iter(controller.axes.values()))
        assert axis.xaxis.label.get_fontsize() == pytest.approx(28)
        assert axis.yaxis.label.get_fontsize() == pytest.approx(28)
        assert any(
            np.allclose(color, to_rgba("red"), atol=1e-12)
            for collection in axis.collections
            for color in collection.get_facecolors()
        )
    finally:
        controller.close()


def test_marker_size_keys_reach_the_box_outline_and_sample_markers() -> None:
    """The markersize and s plot options reach the box outline and sample markers unchanged."""
    domain = zero_measure_domain()
    # markersize is a line marker diameter in points; s is a scatter marker area in points
    # squared (16 is the area of diameter 4). No unit conversion takes place.
    domain.configure(plot_options_box={"markersize": 4}, plot_options_valid={"s": 16})
    controller = create_xray_gui(domain, show=False)
    try:
        # Normal, because Auto scales the markers of a sparse projection.
        controller.window.marker_size_box.setCurrentText("Normal")
        axes = controller.axes[(0, 1)]
        # The solid outlines (full stroke and centerline) are the box of the shown samples; the
        # dashed one is the current box.
        outlines = [
            line
            for line in axes.get_lines()
            if len(line.get_xdata()) == 5 and line.get_linestyle() == "-"
        ]
        assert outlines
        for outline in outlines:
            assert outline.get_markersize() == pytest.approx(4)
        sizes = [item.get_sizes() for item in axes.collections if len(item.get_offsets())]
        assert sizes
        for size in sizes:
            np.testing.assert_allclose(size, 16, atol=1e-12)
    finally:
        controller.close()


def test_box_outlines_cross_every_sample_of_a_dense_projection() -> None:
    """A line of each solution-box outline lies above every sample layer of a dense projection."""
    domain = zero_measure_domain()
    # A dense projection draws its sample classes in interleaved layers; 2,000 samples give
    # the largest number of layers.
    domain.configure(number_samples_per_plot=2_000)
    controller = create_xray_gui(domain, show=False)
    try:
        axes = controller.axes[(0, 1)]
        # The solid box of the shown samples and the dashed current box. The guides at the
        # bounds are straight lines of two points; a box outline has at least four corners.
        outlines = [line for line in axes.get_lines() if len(line.get_xdata()) >= 5]
        assert {line.get_linestyle() for line in outlines} == {"-", "--"}
        samples = [item for item in axes.collections if len(item.get_offsets())]
        assert sum(len(item.get_offsets()) for item in samples) == 2_000
        top = max(item.get_zorder() for item in samples)
        for style in ("-", "--"):
            assert (
                max(line.get_zorder() for line in outlines if line.get_linestyle() == style) > top
            )
    finally:
        controller.close()


def test_default_violation_color_uses_worst_configured_requirement() -> None:
    """A bad design takes the color of the requirement with the largest deficit."""

    class Evaluator:
        """Return the same two unequal violations for every design."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return deficits 2 and 4 and no physical feasibility columns."""
            # Deficit 4 makes the second, blue requirement strictly worst for every sample.
            return DesignEvaluation(
                np.tile([2.0, 4.0], (len(samples), 1)), np.empty((len(samples), 0))
            )

    domain = XRayDomain(
        Evaluator(),
        (DesignVariable("x", 0, 1, 0.2, 0.8), DesignVariable("y", 0, 1, 0.2, 0.8)),
        (
            QuantityOfInterest("first", upper=1, violation_color=(1, 0, 0)),
            QuantityOfInterest("worst", upper=1, violation_color=(0, 0, 1)),
        ),
        number_samples_per_plot=2,
    )
    controller = create_xray_gui(domain, show=False)
    try:
        colors = [
            collection.get_facecolors()[:, :3]
            for collection in controller.axes[(0, 1)].collections
            if len(collection.get_offsets())
        ]
        assert colors
        for color in colors:
            np.testing.assert_allclose(color, np.tile([0, 0, 1], (len(color), 1)), atol=1e-12)
    finally:
        controller.close()


def test_render_plan_counts_the_red_green_blue_alpha_canvas_buffer() -> None:
    """The render plan does not underestimate the bytes of the RGBA canvas pixel buffer."""
    policy = XRayRenderPolicy(render_dpi=40)
    controller = create_xray_gui(constant_measure_domain(), show=False, render_policy=policy)
    try:
        plan = controller.last_render_plan
        assert plan is not None
        pixels = np.asarray(controller.figure.canvas.buffer_rgba())
        assert pixels.nbytes <= plan.raster_bytes
    finally:
        controller.close()


def _process_events_until(condition: Callable[[], bool]) -> None:
    """Process Qt events until ``condition`` holds."""
    # A shown canvas resizes and draws only while Qt processes events.
    while not condition():
        QApplication.processEvents()
        QThread.msleep(10)


def test_single_projection_view_draws_one_tile_and_saves_every_projection(
    tmp_path: Path,
) -> None:
    """Saving one visible tile writes every projection to a distinct portable filename."""
    # "..." becomes "variable". The next name collides on case-insensitive file systems.
    # The first pair already occupies the fallback name for the last pair.
    domain = XRayDomain(
        RadialDeficits(),
        (
            DesignVariable(' force<>:"/\\|?* ', -1, 1, -0.5, 0.5),
            DesignVariable("...", 100, 200, 120, 180),
            DesignVariable("Variable", 0, 1, 0.2, 0.8),
            DesignVariable("Variable_x-0_y-2", 0, 1, 0.2, 0.8),
        ),
        (QuantityOfInterest("q", upper=0.5),),
        desired_pairs=((0, 3), (0, 1), (0, 2)),
        number_samples_per_plot=8,
    )
    controller = create_xray_gui(
        domain, show=False, render_policy=XRayRenderPolicy(render_dpi=40, export_dpi=20)
    )
    try:
        controller.show(block=False)
        window, canvas = controller.window, controller.figure.canvas
        axes = list(controller.axes.values())
        _process_events_until(lambda: controller.ready)
        window.buttons["next_projection"].click()
        _process_events_until(
            lambda: controller.ready and [item.get_visible() for item in axes] == [1, 0, 0]
        )
        # The canvas fits its panel only after a delayed resize, which can follow ready.
        panel = cast(QWidget, cast(Any, canvas).parentWidget())
        _process_events_until(lambda: cast(Any, canvas).height() <= panel.height())
        window.buttons["next_projection"].click()
        _process_events_until(
            lambda: controller.ready and [item.get_visible() for item in axes] == [0, 1, 0]
        )
        # Every projection keeps its axes, so a save writes one image per projection.
        folder = controller.save(tmp_path)
        assert [item.get_visible() for item in axes] == [0, 1, 0]
        files = list(folder.glob("plot_axis_x-*_y-*.png"))
        assert len(files) == len({path.name.casefold() for path in files}) == 3
        # The nine reserved characters become underscores. The outer spaces are stripped.
        assert "plot_axis_x-force" + "_" * 9 + "_y-variable.png" in {path.name for path in files}
        for path in files:
            assert path.resolve().is_relative_to(folder.resolve())
            with Image.open(path) as image:
                pixels = np.asarray(image.convert("RGB")).reshape(-1, 3)
                assert np.any(np.ptp(pixels, axis=0) > 0)
    finally:
        controller.close()


def test_axis_label_renders_scripts_only_where_they_read_as_scripts() -> None:
    """Axis labels render short scripts as TeX and keep a separating underscore literal."""
    assert _axis_label("d_{1c}", "m") == r"$\mathrm{d_{1c}}$ [m]"
    assert _axis_label("F_1", "m/s^2") == r"$\mathrm{F_1}$ [$\mathrm{m/s^2}$]"
    # TeX would read energy_balance as energy with the subscript b.
    assert _axis_label("energy_balance", "") == "energy_balance"
    assert _axis_label("a_", "") == "a_"
    assert _axis_label("_b", "") == "_b"
    assert _axis_label("a_b_c", "") == "a_b_c"


def test_projection_title_counts_the_good_samples_inside_the_box() -> None:
    """Each projection title counts only the good samples inside its box."""

    class LeftHalf:
        """Accept designs whose first coordinate lies at or below one half."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the deficit ``x - 0.5`` and no physical feasibility columns."""
            return DesignEvaluation(samples[:, :1] - 0.5, np.empty((len(samples), 0)))

    # The box [0.25, 0.75]^2 straddles x = 0.5, so about half of its samples are bad.
    domain = XRayDomain(
        LeftHalf(),
        (DesignVariable("x", 0, 1, 0.25, 0.75), DesignVariable("y", 0, 1, 0.25, 0.75)),
        (QuantityOfInterest("q", upper=0.0),),
        number_samples_per_plot=400,
    )
    controller = create_xray_gui(domain, show=False, rng=3)
    try:
        samples = controller.runtime.projections[0].samples
        inside = np.all((samples >= 0.25) & (samples <= 0.75), axis=1)
        good = inside & (samples[:, 0] <= 0.5)
        assert 0 < np.count_nonzero(good) < np.count_nonzero(inside)
        count, total = np.count_nonzero(good), np.count_nonzero(inside)
        share = round(100 * count / total)
        # A narrow tile shortens the prefix, so only the counts are checked.
        expected = f": {count:,} of {total:,} good ({share} %)"
        assert controller.axes[(0, 1)].get_title().endswith(expected)
    finally:
        controller.close()


def test_class_shares_display_shades_cells_by_their_good_share() -> None:
    """Class shares shade each cell by its own good share, with markers hidden."""

    class LeftHalf:
        """Accept designs whose first coordinate lies at or below one half."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the deficit ``x - 0.5`` and no physical feasibility columns."""
            return DesignEvaluation(samples[:, :1] - 0.5, np.empty((len(samples), 0)))

    domain = XRayDomain(
        LeftHalf(),
        (DesignVariable("x", 0, 1, 0.25, 0.75), DesignVariable("y", 0, 1, 0.25, 0.75)),
        (QuantityOfInterest("q", upper=0.0),),
        number_samples_per_plot=2_500,
    )
    controller = create_xray_gui(domain, show=False, rng=3)
    try:
        controller.window.show_box.setCurrentText("Class shares")
        axes = controller.axes[(0, 1)]
        assert not any(item.get_visible() for item in axes.collections)
        shaded = [
            item
            for item in axes.patches
            if item.get_label() == "_share" and item.get_facecolor()[3] > 0
        ]
        # A cell wholly left of 0.5 is all good and takes the strongest shade; a cell wholly
        # right of 0.5 has no good sample and no shade. The first shade is "all good". Each
        # cell is a closed rectangle: four corners and one closing vertex.
        cells = [item.get_path().vertices.reshape(-1, 5, 2)[:, :4] for item in shaded]
        left, right = cells[0][:, :, 0].min(axis=1), cells[0][:, :, 0].max(axis=1)
        # The all-good cells start at the lower bound and end at or left of 0.5; no shaded
        # cell lies wholly right of 0.5.
        assert left.min() == pytest.approx(0.0)
        assert right.max() <= 0.5 + 1e-12
        assert all(np.all(item[:, :, 0].min(axis=1) < 0.5 - 1e-12) for item in cells)
        # The box bounds are cell edges, so no cell straddles them.
        edges = np.concatenate(
            [
                item.get_path().vertices[:, 0]
                for item in axes.patches
                if item.get_label() == "_share"
            ]
        )
        assert np.any(np.isclose(edges, 0.25)) and np.any(np.isclose(edges, 0.75))
    finally:
        controller.close()


def test_share_cells_count_a_sample_on_the_upper_box_bound_inside_the_box() -> None:
    """A sample on the upper box bound falls in the last share cell inside the box."""
    edges = _cell_edges(0.0, 1.0, 0.25, 0.75, 4, 2)
    np.testing.assert_allclose(edges, [0.0, 0.25, 0.5, 0.75, 1.0])
    # Title box counts include the bounds, so 0.75 belongs to cell 2, not to cell 3 above it.
    cells = _cell_index(edges, np.array([0.7, 0.75, 0.8, 1.0]), 0.75)
    np.testing.assert_array_equal(cells, [2, 2, 3, 3])
    # A narrow box refines only the box, not the whole interval, into a few cells.
    assert len(_cell_edges(0.0, 1.0, 0.5, 0.5001, 5, 1)) - 1 <= 7
