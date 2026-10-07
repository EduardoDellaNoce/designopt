"""Check model edits, bound dragging, and displayed sample quantities.

Use controlled coordinates and requirement values to keep displayed state associated with the
current domain.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from designopt.sso.models import DesignEvaluation
from designopt.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain
from designopt.xray import XRayRenderPolicy, create_xray_gui


def _domain() -> XRayDomain:
    """Use different variable units and two independently controllable requirements."""
    return XRayDomain(
        lambda samples: np.zeros((len(samples), 2)),
        (
            DesignVariable("x", -1, 1, -0.5, 0.5),
            DesignVariable("y", 100, 200, 120, 180),
            DesignVariable("z", 0, 1, 0.2, 0.8),
        ),
        (QuantityOfInterest("q0", upper=1), QuantityOfInterest("q1", upper=1)),
        desired_pairs=((0, 1), (1, 2)),
        number_samples_per_plot=2,
    )


def test_setter_then_other_checkbox_preserves_both_model_edits() -> None:
    """A stale checkbox cannot undo a prior programmatic activation edit."""
    controller = create_xray_gui(_domain(), show=False)
    try:
        controller.set_qoi_active(0, False)
        assert controller.qoi_checkboxes is not None
        controller.qoi_checkboxes.set_active(1)
        np.testing.assert_array_equal(
            controller.domain.get_quantities_of_interest_active_status(), [False, False]
        )
    finally:
        controller.close()


def test_cross_axes_motion_preserves_origin_interval() -> None:
    """A y-coordinate in different units cannot edit an x boundary."""
    controller = create_xray_gui(_domain(), show=False)
    try:
        first, other = controller.axes[(0, 1)], controller.axes[(1, 2)]
        controller._on_mouse_press(SimpleNamespace(inaxes=first, xdata=-0.5, ydata=150))
        controller._on_mouse_motion(SimpleNamespace(inaxes=other, xdata=150, ydata=0.5))
        np.testing.assert_allclose(
            controller.domain.get_design_box(0).ravel(), [-0.5, 0.5], atol=1e-12
        )
    finally:
        controller.close()


def test_exact_editor_accepts_disjoint_bounds_atomically_and_restores_rejection() -> None:
    """Complete row edits accept a new geometry and rejected text resets visibly.

    Use two variables and render at 72 dots per inch (DPI). Row validation and worker completion
    do not depend on additional projection panels or pixel resolution.
    """
    domain = XRayDomain(
        lambda samples: np.zeros((len(samples), 2)),
        (DesignVariable("x", -1, 1, -0.5, 0.5), DesignVariable("y", 100, 200, 120, 180)),
        (QuantityOfInterest("q0", upper=1), QuantityOfInterest("q1", upper=1)),
        number_samples_per_plot=2,
    )
    controller = create_xray_gui(domain, show=False, render_policy=XRayRenderPolicy(render_dpi=72))
    try:
        controller.open_editor()
        for column, value in (
            ("space_lower", "10"),
            ("space_upper", "20"),
            ("box_lower", "12.00000001"),
            ("box_upper", "18"),
        ):
            controller.editors[f"Design:0:{column}"].set_val(value)
        controller._apply_editor_row(0)
        np.testing.assert_allclose(
            controller.domain.get_design_space(0).ravel(), [10, 20], atol=1e-12
        )
        np.testing.assert_allclose(
            controller.domain.get_design_box(0).ravel(), [12.00000001, 18], atol=1e-12
        )
        handle = controller.active_job
        assert handle is not None
        assert controller.job_service.wait(handle, 5)
        controller.poll_jobs()
        controller.editors["Design:0:box_upper"].set_val("nan")
        controller._apply_editor_row(0)
        np.testing.assert_allclose(
            float(controller.editors["Design:0:box_upper"].text), 18, atol=1e-12
        )
        assert controller.last_error is not None
    finally:
        controller.close()


def test_nearest_selection_retains_raw_quantity_without_new_evaluation() -> None:
    """Nearest selection exposes cached raw quantities and effective deficits."""
    domain = _domain()
    evaluated_rows: list[int] = []

    def observed_evaluator(samples: np.ndarray) -> np.ndarray:
        """Record actual model work before returning the controlled raw quantities."""
        evaluated_rows.append(len(samples))
        return np.zeros((len(samples), 2))

    domain.evaluator = observed_evaluator
    controller = create_xray_gui(domain, show=False)
    try:
        assert controller.ready
        completed_work = sum(evaluated_rows)
        assert completed_work > 0
        selected = controller.select_nearest((0, 1), 0, 150)
        assert selected is not None
        assert sum(evaluated_rows) == completed_work
        np.testing.assert_allclose(
            controller.runtime.selected_quantities["performance_measure"], [0, 0], atol=1e-12
        )
        np.testing.assert_allclose(
            controller.runtime.selected_quantities["performance_deficit"], [-1, -1], atol=1e-12
        )
    finally:
        controller.close()


def test_render_failure_preserves_valid_drag_controls_and_recovers() -> None:
    """A rejected scatter style cannot leave invalid plotted boundaries in the live controller."""
    controller = create_xray_gui(_domain(), show=False)
    try:
        controller.domain.configure({"plot_options_good": {"invalid_artist_option": 1}})
        controller.refresh(evaluate=False)
        assert controller.last_error is not None
        assert {0, 1} <= controller.view.draggable_vertical_lines.keys()
        for index in (0, 1):
            lines = controller.view.draggable_vertical_lines[index]
            assert lines
            assert all(line.axes in controller.axes.values() for line in lines)
        assert controller.view.draggable_horizontal_lines[2]
        controller.domain.configure({"plot_options_good": {}})
        controller.refresh()
        assert controller.ready
        assert {0, 1} <= controller.view.draggable_vertical_lines.keys()
        axes = controller.axes[(0, 1)]
        controller._on_mouse_press(SimpleNamespace(inaxes=axes, xdata=-0.5, ydata=150))
        controller._on_mouse_motion(SimpleNamespace(inaxes=axes, xdata=-0.4, ydata=150))
        controller._on_mouse_release(SimpleNamespace(inaxes=axes, xdata=-0.4, ydata=150))
        np.testing.assert_allclose(
            controller.domain.get_design_box(0).ravel(), [-0.4, 0.5], atol=1e-12
        )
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
