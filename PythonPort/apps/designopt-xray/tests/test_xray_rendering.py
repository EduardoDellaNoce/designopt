"""Check X-Ray rendering options, violation colors, raster limits, and status-text wrapping.

Domain plotting options reach the drawn artists. A bad design takes the color of its worst
violated requirement. The render policy estimates raster memory before it creates a canvas or
an export, so an oversized request fails before allocation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from matplotlib.colors import to_rgba
from xray_domains import (
    constant_measure_domain,
    zero_measure_domain,
)

from designopt.core import DesignEvaluation
from designopt.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain, XRayResourceLimits
from designopt.xray import XRayRenderPolicy, create_xray_gui
from designopt.xray.gui import wrap_text_to_limit


def test_wrap_text_to_limit_preserves_word_boundaries() -> None:
    """Text wraps at spaces, preserves long words, and validates the width."""

    assert wrap_text_to_limit("alpha beta gamma", 10) == "alpha beta\ngamma"
    assert wrap_text_to_limit("short text", 20) == "short text"
    assert wrap_text_to_limit("", 5) == ""
    assert wrap_text_to_limit("encyclopedia x", 5) == "encyclopedia\nx"
    for invalid in (0, -1, 1.5, np.inf, np.nan, "five", True):
        with pytest.raises(ValueError):
            wrap_text_to_limit("text", invalid)  # type: ignore[arg-type]


def test_color_and_label_options_reach_rendered_artists() -> None:
    """Color aliases and label formatting are applied through the public factory."""
    domain = zero_measure_domain()
    domain.configure(plot_options_good={"Color": "red"}, axis_labels_options={"FontSize": 28})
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


def test_marker_size_keys_reach_the_bound_lines_and_sample_markers() -> None:
    """MarkerSize 4 is a marker diameter in points.

    The bound lines keep the diameter 4. The sample scatter markers get the area 4**2 = 16,
    because a scatter marker size is an area. The controller builds with both options.
    """
    domain = zero_measure_domain()
    domain.configure(plot_options_box={"MarkerSize": 4}, plot_options_good={"MarkerSize": 4})
    controller = create_xray_gui(domain, show=False)
    try:
        axes = controller.axes[(0, 1)]
        lines = axes.get_lines()
        assert lines
        assert all(line.get_markersize() == pytest.approx(4) for line in lines)
        sizes = [item.get_sizes() for item in axes.collections if len(item.get_offsets())]
        assert sizes
        for size in sizes:
            np.testing.assert_allclose(size, 16, atol=1e-12)
    finally:
        controller.close()


def test_default_violation_color_uses_worst_configured_requirement() -> None:
    """The larger normalized violation identifies its declared quantity color."""

    class Evaluator:
        """Return literal unequal violations for every design."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Expose two deficits with the second strictly worse."""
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


def test_frontend_admission_rejects_canvas_larger_than_domain_memory_limit() -> None:
    """A small engine plan does not authorize a much larger red, green, blue, and alpha (RGBA)
    canvas.
    """
    domain = constant_measure_domain()
    domain.resource_limits = XRayResourceLimits(maximum_memory_estimate_bytes=16_384)
    with pytest.raises(ValueError, match="renderer raster"):
        create_xray_gui(domain, show=False)


def test_frontend_policy_admits_controlled_canvas_and_rejects_export_before_creation(
    tmp_path: Path,
) -> None:
    """Separate current/export dots-per-inch (DPI) estimates are enforced before raster export."""
    policy = XRayRenderPolicy(render_dpi=40, export_dpi=300, maximum_raster_bytes=2_000_000)
    controller = create_xray_gui(constant_measure_domain(), show=False, render_policy=policy)
    try:
        plan = controller.last_render_plan
        assert plan.raster_bytes <= policy.maximum_raster_bytes
        pixels = np.asarray(controller.figure.canvas.buffer_rgba())
        assert pixels.nbytes <= plan.raster_bytes
        with pytest.raises(ValueError, match="renderer raster"):
            controller.save(tmp_path / "uncreated")
        assert not (tmp_path / "uncreated").exists()
    finally:
        controller.close()
