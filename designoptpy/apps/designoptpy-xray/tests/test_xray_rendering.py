# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check X-Ray rendering options, violation colors, render plans, and status-text wrapping.

Domain plotting options reach the drawn artists. A bad design takes the color of its worst
violated requirement. The render plan records the bytes of the canvas pixel buffer. The
single-projection view draws one tile.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from matplotlib.colors import to_rgba
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QWidget
from xray_domains import (
    constant_measure_domain,
    mixed_unit_domain,
    zero_measure_domain,
)

from designoptpy.core import DesignEvaluation
from designoptpy.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain
from designoptpy.xray import XRayRenderPolicy, create_xray_gui
from designoptpy.xray.gui import _axis_label, _cell_edges, _cell_index, wrap_text_to_limit


def test_wrap_text_to_limit_preserves_word_boundaries() -> None:
    """Text wraps at spaces, preserves long words, and validates the width.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Width must be a positive finite integer; words remain intact even when wider than the
    limit.

    Regression: status wrapping splitting long words or accepting invalid line widths.
    """

    assert wrap_text_to_limit("alpha beta gamma", 10) == "alpha beta\ngamma"
    assert wrap_text_to_limit("short text", 20) == "short text"
    assert wrap_text_to_limit("", 5) == ""
    assert wrap_text_to_limit("encyclopedia x", 5) == "encyclopedia\nx"
    for invalid in (0, -1, 1.5, np.inf, np.nan, "five", True):
        with pytest.raises(ValueError):
            wrap_text_to_limit("text", invalid)  # type: ignore[arg-type]


def test_color_and_label_options_reach_rendered_artists() -> None:
    """Matplotlib color and font keys are applied through the public factory.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Artist accessors expose the applied red color and 28-point labels.

    Regression: public plotting options failing to reach colors or axis labels.
    """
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
    """The line key markersize and the scatter key s reach their artists unchanged.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    ``markersize`` is a line marker diameter in points, so the solid box outline gets the
    diameter 4. ``s`` is a scatter marker area in points squared, so the sample markers get the
    area 16, the area of a marker with diameter 4. No unit conversion takes place. The test
    selects the Normal marker size, because Auto scales the markers of a sparse projection.

    Regression: A plot option key or value being changed between the domain and Matplotlib.
    """
    domain = zero_measure_domain()
    domain.configure(plot_options_box={"markersize": 4}, plot_options_valid={"s": 16})
    controller = create_xray_gui(domain, show=False)
    try:
        controller.window.marker_size_box.setCurrentText("Normal")
        axes = controller.axes[(0, 1)]
        # The solid outline is the box of the shown samples; the dashed one is the current box.
        outlines = [
            line
            for line in axes.get_lines()
            if len(line.get_xdata()) == 5 and line.get_linestyle() == "-"
        ]
        assert len(outlines) == 1
        assert outlines[0].get_markersize() == pytest.approx(4)
        sizes = [item.get_sizes() for item in axes.collections if len(item.get_offsets())]
        assert sizes
        for size in sizes:
            np.testing.assert_allclose(size, 16, atol=1e-12)
    finally:
        controller.close()


def test_box_outlines_lie_above_every_sample_of_a_dense_projection() -> None:
    """Both solution-box outlines lie above every sample marker of a dense projection.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A dense projection draws its sample classes in interleaved layers, so each class shows
    about in proportion to its count. 2,000 samples give the largest number of layers.

    Regression: the upper sample layers drawn above the box outlines, which hid the solution
    box of a dense projection.
    """
    domain = zero_measure_domain()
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
        assert max(item.get_zorder() for item in samples) < min(
            line.get_zorder() for line in outlines
        )
    finally:
        controller.close()


def test_default_violation_color_uses_worst_configured_requirement() -> None:
    """The larger normalized violation identifies its declared quantity color.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Deficits two and four make the second, blue requirement strictly worst for every sample.

    Regression: violation coloring using an earlier requirement instead of the largest deficit.
    """

    class Evaluator:
        """Return literal unequal violations for every design."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Expose two deficits with the second strictly worse.

            Parameters
            ----------
            samples : np.ndarray
                Finite real design matrix with one sample per row and the enclosing
                controlled domain's coordinate width.

            Returns
            -------
            DesignEvaluation
                A DesignEvaluation with performance columns two and four and no physical
                constraints.

            Notes
            -----
            The second deficit is strictly largest and must identify the second
            requirement's blue color.
            """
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
    """The plan of the window canvas covers its red, green, blue, and alpha (RGBA) pixels.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each red, green, blue, and alpha channel contributes to the measured raster bytes.

    Regression: render planning underestimating the canvas pixel-buffer memory.
    """
    policy = XRayRenderPolicy(render_dpi=40)
    controller = create_xray_gui(constant_measure_domain(), show=False, render_policy=policy)
    try:
        plan = controller.last_render_plan
        assert plan is not None
        pixels = np.asarray(controller.figure.canvas.buffer_rgba())
        assert pixels.nbytes <= plan.raster_bytes
    finally:
        controller.close()


def _process_events_until(condition: Callable[[], bool], seconds: float = 5.0) -> bool:
    """Process Qt events until a condition holds or the time limit passes.

    Parameters
    ----------
    condition : Callable[[], bool]
        No-argument check of the window state.
    seconds : float, default=5.0
        Positive longest wait in seconds.

    Returns
    -------
    bool
        The last result of ``condition``.

    Notes
    -----
    A shown canvas resizes and draws only while Qt processes events. The wait has a limit, so a
    missing event fails the test instead of blocking it.
    """
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        QApplication.processEvents()
        QThread.msleep(10)
    return condition()


def test_single_projection_view_draws_one_tile_and_saves_every_projection(
    tmp_path: Path,
) -> None:
    """The single-projection view holds one tile on its canvas, and a save keeps every pair.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for the save folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The window shows three projections. In the single-projection view, the canvas has the
    size of one tile, so it is not taller than its panel, and only the chosen projection is
    visible. Next Projection shows the second projection on the same tile. Every projection
    keeps its axes, so the figure still shows the retained result, ``ready`` holds, and a save
    writes one image per projection. The projection area fits its canvas only after a delayed
    resize, which can follow ``ready``, so the test processes Qt events until the canvas fits
    its panel, with a time limit.

    Regression: a single-projection canvas that stacks every projection, or a save from this
    view that loses projections.
    """
    domain = replace(mixed_unit_domain(), desired_pairs=((0, 1), (0, 2), (1, 2)))
    controller = create_xray_gui(
        domain, show=False, render_policy=XRayRenderPolicy(render_dpi=40, export_dpi=20)
    )
    try:
        controller.show(block=False)
        window, canvas = controller.window, controller.figure.canvas
        axes = list(controller.axes.values())
        assert _process_events_until(lambda: controller.ready)
        window.buttons["next_projection"].click()
        assert _process_events_until(
            lambda: controller.ready and [item.get_visible() for item in axes] == [1, 0, 0]
        )
        panel = cast(QWidget, cast(Any, canvas).parentWidget())
        assert _process_events_until(lambda: cast(Any, canvas).height() <= panel.height())
        window.buttons["next_projection"].click()
        assert _process_events_until(
            lambda: controller.ready and [item.get_visible() for item in axes] == [0, 1, 0]
        )
        folder = controller.save(tmp_path)
        assert len(list(folder.glob("plot_axis_*.png"))) == 3
        assert [item.get_visible() for item in axes] == [0, 1, 0]
    finally:
        controller.close()


def test_axis_label_renders_scripts_only_where_they_read_as_scripts() -> None:
    """Short scripts render, and a separating underscore stays literal.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    TeX reads ``energy_balance`` as ``energy`` with the subscript ``b``, which is not what the name
    means. The label keeps such a name literal.

    Regression: a label that reads ``energy`` with a subscript ``b``.
    """
    assert _axis_label("d_{1c}", "m") == r"$\mathrm{d_{1c}}$ [m]"
    assert _axis_label("F_1", "m/s^2") == r"$\mathrm{F_1}$ [$\mathrm{m/s^2}$]"
    assert _axis_label("energy_balance", "") == "energy_balance"
    assert _axis_label("a_", "") == "a_"
    assert _axis_label("_b", "") == "_b"
    assert _axis_label("a_b_c", "") == "a_b_c"


def test_projection_title_counts_the_good_samples_inside_the_box() -> None:
    """Each projection title states how many samples inside its box are good.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The model accepts a design when its first coordinate is below 0.5. The box covers
    ``[0.25, 0.75]`` in both variables, so about half of the samples inside it are bad. The
    test counts the retained samples inside the box itself and compares the title.

    Regression: a title that counts samples outside the box, or counts bad samples as good.
    """

    class LeftHalf:
        """Accept designs whose first coordinate lies below one half."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the normalized deficit ``x - 0.5`` and no physical columns.

            Parameters
            ----------
            samples : np.ndarray
                Finite real design matrix with one sample per row and two columns.

            Returns
            -------
            DesignEvaluation
                One performance deficit column, positive (bad) at ``x > 0.5``, and zero
                physical feasibility columns.
            """
            return DesignEvaluation(samples[:, :1] - 0.5, np.empty((len(samples), 0)))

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
        expected = f"Solid box: {count:,} of {total:,} good ({share} %)"
        assert controller.axes[(0, 1)].get_title() == expected
    finally:
        controller.close()


def test_class_shares_display_shades_cells_by_their_good_share() -> None:
    """The Class shares display shades a cell by the share of its good samples.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The model accepts a design when its first coordinate is at most one half. The box bounds
    0.25 and 0.75 are cell edges. A cell that lies wholly left of 0.5 holds only good samples,
    so it takes the strongest shade (all good); a cell that lies wholly right of 0.5 holds no
    good sample, so it has no shade. The markers are hidden in this display.

    Regression: shares that count samples of other cells, cells that straddle a box bound, or
    markers drawn on top of the shares.
    """

    class LeftHalf:
        """Accept designs whose first coordinate lies at or below one half."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the normalized deficit ``x - 0.5`` and no physical columns.

            Parameters
            ----------
            samples : np.ndarray
                Finite real design matrix with one sample per row and two columns.

            Returns
            -------
            DesignEvaluation
                One performance deficit column, positive (bad) at ``x > 0.5``, and zero
                physical feasibility columns.
            """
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
        # The first shade is "all good". Each cell is a closed rectangle: four corners and one
        # closing vertex.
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
    """A sample on the upper box bound counts in the share cell inside the box.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The box counts of the titles include the bounds, so a sample exactly on the upper bound is
    inside the box. The share cells must agree: such a sample belongs to the last cell inside
    the box, not to the first cell above it. A narrow box refines only the box, not the whole
    interval.

    Regression: failures on the upper bound drawn outside the box, so a supported inside cell
    looked all good; or a narrow box that split the whole design space into thousands of cells.
    """
    edges = _cell_edges(0.0, 1.0, 0.25, 0.75, 4, 2)
    np.testing.assert_allclose(edges, [0.0, 0.25, 0.5, 0.75, 1.0])
    cells = _cell_index(edges, np.array([0.7, 0.75, 0.8, 1.0]), 0.75)
    np.testing.assert_array_equal(cells, [2, 2, 3, 3])
    assert len(_cell_edges(0.0, 1.0, 0.5, 0.5001, 5, 1)) - 1 <= 7
