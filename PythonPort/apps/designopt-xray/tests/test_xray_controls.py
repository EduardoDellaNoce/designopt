"""Check X-Ray sliders, checkboxes, bound dragging, and programmatic record setters.

Each control edits the domain records. A rejected edit must leave every record unchanged, and
a control must edit only the record that it shows. Mouse gestures use canvas events at data
coordinates, so the tests do not depend on pixel positions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from matplotlib.patches import Rectangle
from numpy.testing import assert_allclose
from xray_domains import (
    RadialDeficits,
    editing_controller,
    metadata_variables,
    mixed_unit_domain,
    parameter_domain,
    zero_measure_domain,
)

from designopt.sso import (
    QuantityOfInterest,
    XRayDomain,
    XRaySession,
)
from designopt.xray import XRayRenderPolicy, create_xray_gui


def test_controller_widgets_attach_to_its_owned_figure(tmp_path: Path) -> None:
    """Bounds controls belong to the controller figure and show the current solution box."""
    controller = editing_controller(tmp_path)
    try:
        assert (0, 1) in controller.axes
        for slider, variable in zip(controller.sliders, controller.domain.variables, strict=True):
            assert slider.ax.figure is controller.figure
            assert_allclose(slider.val, [variable.box_lower, variable.box_upper], atol=1e-12)
        assert controller.view.draggable_vertical_lines[0]
    finally:
        controller.close()


def test_slider_edit_requires_refresh_before_sample_selection(tmp_path: Path) -> None:
    """Changing bounds makes old samples historical until refresh evaluates the edited domain."""
    controller = editing_controller(tmp_path)
    try:
        controller.sliders[0].set_val((3, 7))
        assert_allclose(controller.domain.get_design_box(0), [[3], [7]], atol=1e-12)
        assert controller.select_nearest((0, 1), 0, 0) is None
        controller.refresh()
        selected = controller.select_nearest((0, 1), 0, 0)
        assert selected is not None
        assert controller.runtime.selected_values is not None
        assert_allclose(selected, controller.runtime.selected_values, atol=1e-12)
    finally:
        controller.close()


def test_rebuilt_controls_use_updated_design_space_and_qoi_state(tmp_path: Path) -> None:
    """Rebuilt controls accept expanded bounds and update the active requirement."""

    domain = XRayDomain(
        RadialDeficits(),
        metadata_variables(),
        (QuantityOfInterest("q", lower=-1.0, upper=0.5),),
        number_samples_per_plot=8,
    )
    runtime = XRaySession(domain, save_directory=tmp_path)
    controller = create_xray_gui(
        domain,
        runtime,
        show=False,
        rng=np.random.default_rng(4),
    )
    try:
        first = domain.variables[0]
        controller.set_design_space(0, first.lower - 0.5, first.upper + 0.5)
        slider = controller.sliders[0]
        assert slider.valmin == pytest.approx(first.lower - 0.5)
        assert slider.valmax == pytest.approx(first.upper + 0.5)
        slider.set_val((first.box_lower, first.upper + 0.25))
        assert domain.variables[0].box_upper == pytest.approx(first.upper + 0.25)
        assert controller.qoi_checkboxes is not None
        controller.qoi_checkboxes.set_active(0)
        assert not domain.quantities_of_interest[0].active
        controller.figure.canvas.draw()
    finally:
        controller.close()


def test_controller_drag_events_update_only_the_selected_box_bound(tmp_path: Path) -> None:
    """A press/motion/release gesture changes the chosen lower endpoint."""
    controller = editing_controller(tmp_path)
    domain, runtime = controller.domain, controller.runtime
    try:
        axes = next(iter(controller.axes.values()))
        pair = next(iter(controller.axes))
        canvas = controller.figure.canvas
        far_x, far_y = axes.transData.transform((0.0, 0.0))
        canvas.callbacks.process(
            "button_press_event", MouseEvent("button_press_event", canvas, far_x, far_y, button=1)
        )
        assert runtime.selected_values is not None
        lower = domain.variables[pair[0]].box_lower
        press_x, press_y = axes.transData.transform((lower, 0.0))
        move_x, move_y = axes.transData.transform((lower + 0.25, 0.0))
        canvas.callbacks.process(
            "button_press_event",
            MouseEvent("button_press_event", canvas, press_x, press_y, button=1),
        )
        canvas.callbacks.process(
            "motion_notify_event",
            MouseEvent("motion_notify_event", canvas, move_x, move_y, button=1),
        )
        canvas.callbacks.process(
            "button_release_event",
            MouseEvent("button_release_event", canvas, move_x, move_y, button=1),
        )
        assert domain.variables[pair[0]].box_lower == pytest.approx(lower + 0.25)
    finally:
        controller.close()


def test_boundary_patches_honor_domain_patch_configuration(tmp_path: Path) -> None:
    """patch_relative_width/patch_alpha/patch_options drive the rendered patches."""

    domain = XRayDomain(
        RadialDeficits(),
        metadata_variables(),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=8,
        patch_relative_width=0.2,
        patch_alpha=0.4,
        patch_options={"EdgeColor": "red", "FaceColor": "yellow"},
    )
    runtime = XRaySession(domain, save_directory=tmp_path)
    controller = create_xray_gui(
        domain,
        runtime,
        show=False,
        rng=np.random.default_rng(3),
    )
    try:
        axes = next(iter(controller.axes.values()))
        pair = next(iter(controller.axes))
        patch_artists = [item for item in axes.patches if isinstance(item, Rectangle)]
        assert patch_artists
        for patch_artist in patch_artists:
            assert patch_artist.get_alpha() == pytest.approx(0.4)
            assert_allclose(patch_artist.get_edgecolor()[:3], [1.0, 0.0, 0.0], atol=1e-12)
            assert_allclose(patch_artist.get_facecolor()[:3], [1.0, 1.0, 0.0], atol=1e-12)
        expected_width = 0.4 * (domain.variables[pair[0]].upper - domain.variables[pair[0]].lower)
        expected_height = 0.4 * (domain.variables[pair[1]].upper - domain.variables[pair[1]].lower)
        assert any(item.get_width() == pytest.approx(expected_width) for item in patch_artists)
        assert any(item.get_height() == pytest.approx(expected_height) for item in patch_artists)

        lower = domain.variables[pair[0]].box_lower
        # A press just inside the wide (20%) patch, well beyond the old
        # hard-coded 1.5% tolerance, must still start a drag.
        span = domain.variables[pair[0]].upper - domain.variables[pair[0]].lower
        canvas = controller.figure.canvas
        press_x, press_y = axes.transData.transform((lower + 0.1 * span, 0.0))
        move_x, move_y = axes.transData.transform((lower + 0.2 * span, 0.0))
        canvas.callbacks.process(
            "button_press_event",
            MouseEvent("button_press_event", canvas, press_x, press_y, button=1),
        )
        canvas.callbacks.process(
            "motion_notify_event",
            MouseEvent("motion_notify_event", canvas, move_x, move_y, button=1),
        )
        canvas.callbacks.process(
            "button_release_event",
            MouseEvent("button_release_event", canvas, move_x, move_y, button=1),
        )
        assert domain.variables[pair[0]].box_lower == pytest.approx(lower + 0.2 * span)
    finally:
        controller.close()


def test_cross_axes_motion_preserves_origin_interval() -> None:
    """A y-coordinate in different units cannot edit an x boundary."""
    controller = create_xray_gui(mixed_unit_domain(), show=False)
    try:
        first, other = controller.axes[(0, 1)], controller.axes[(1, 2)]
        canvas = controller.figure.canvas
        canvas.draw()
        for name, axes, point in (
            ("button_press_event", first, (-0.5, 150)),
            ("motion_notify_event", other, (150, 0.5)),
        ):
            x, y = axes.transData.transform(point)
            canvas.callbacks.process(name, MouseEvent(name, canvas, x, y, button=1))
        np.testing.assert_allclose(
            controller.domain.get_design_box(0).ravel(), [-0.5, 0.5], atol=1e-12
        )
    finally:
        controller.close()


def test_render_failure_preserves_valid_drag_controls_and_recovers() -> None:
    """A rejected scatter style cannot leave invalid plotted boundaries in the live controller."""
    controller = create_xray_gui(mixed_unit_domain(), show=False)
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
        canvas = controller.figure.canvas
        canvas.draw()
        for name, point in (
            ("button_press_event", (-0.5, 150)),
            ("motion_notify_event", (-0.4, 150)),
            ("button_release_event", (-0.4, 150)),
        ):
            x, y = axes.transData.transform(point)
            canvas.callbacks.process(name, MouseEvent(name, canvas, x, y, button=1))
        np.testing.assert_allclose(
            controller.domain.get_design_box(0).ravel(), [-0.4, 0.5], atol=1e-12
        )
    finally:
        controller.close()


def test_setter_then_other_checkbox_preserves_both_model_edits() -> None:
    """A stale checkbox cannot undo a prior programmatic activation edit."""
    controller = create_xray_gui(mixed_unit_domain(), show=False)
    try:
        controller.set_qoi_active(0, False)
        assert controller.qoi_checkboxes is not None
        controller.qoi_checkboxes.set_active(1)
        np.testing.assert_array_equal(
            controller.domain.get_quantities_of_interest_active_status(), [False, False]
        )
    finally:
        controller.close()


def test_duplicate_qoi_labels_toggle_the_clicked_requirement() -> None:
    """Checkbox positions remain aligned when display labels are identical."""
    domain = zero_measure_domain()
    domain.evaluator = lambda x: np.ones((len(x), 2))
    domain.set_quantities_of_interest(
        (
            QuantityOfInterest("q1", upper=0, display_name="duplicate"),
            QuantityOfInterest("q2", upper=0, display_name="duplicate"),
        )
    )
    controller = create_xray_gui(domain, show=False)
    try:
        assert controller.qoi_checkboxes is not None
        controller.qoi_checkboxes.set_active(1)
        np.testing.assert_array_equal(
            domain.get_quantities_of_interest_active_status(), [True, False]
        )
    finally:
        controller.close()


def test_controller_setters_preserve_valid_state_after_rejected_edits(tmp_path: Path) -> None:
    """Programmatic setters preserve valid domain state after rejected edits."""
    controller = editing_controller(tmp_path)
    domain, runtime = controller.domain, controller.runtime
    try:
        controller.set_solution_box(0, 3.0, 7.0)
        assert_allclose(domain.get_design_box(0), [[3.0], [7.0]])
        controller.set_design_space(0, -1.0, 11.0)
        assert_allclose(domain.get_design_space(0), [[-1.0], [11.0]])
        with pytest.raises(ValueError, match="solution box"):
            controller.set_design_space(0, 4.0, 6.0)
        with pytest.raises(ValueError, match="normalized-deficit"):
            controller.set_qoi_limits(0, -2.0, 2.0)
        assert_allclose(domain.get_quantities_of_interest_limits(0), [[-1.0], [0.5]])
        with pytest.raises(ValueError, match="normalized-deficit"):
            controller.set_qoi_limits(0, 3.0, 2.0)
        controller.set_parameter(0, 5.0)
        assert_allclose(domain.get_design_parameters(), [5.0])
        controller.set_qoi_active(0, False)
        assert not domain.get_quantities_of_interest_active_status()[0]
        controller.set_qoi_active(0, True)
        assert controller.refresh(evaluate=False) == runtime.projections
    finally:
        controller.close()


def test_paired_limit_failure_preserves_prior_interval() -> None:
    """An invalid upper limit cannot commit a new lower limit."""
    domain = zero_measure_domain()
    before = domain.get_quantities_of_interest_limits()
    controller = create_xray_gui(domain, show=False)
    try:
        with pytest.raises(ValueError):
            controller.set_qoi_limits(0, -2, np.nan)
        np.testing.assert_allclose(domain.get_quantities_of_interest_limits(), before, atol=1e-12)
    finally:
        controller.close()


@pytest.mark.parametrize("index", [-1, 99, True, 0.5])
@pytest.mark.parametrize(
    "method,args",
    [
        ("set_solution_box", (0.1, 0.9)),
        ("set_design_space", (-1, 2)),
        ("set_qoi_limits", (-1, 2)),
        ("set_qoi_active", (False,)),
        ("set_parameter", (0.9,)),
    ],
)
def test_public_record_setters_reject_invalid_indices_without_changing_state(
    index: object, method: str, args: tuple[object, ...]
) -> None:
    """Negative indexing, Boolean indexing, and invalid records cannot change another record."""
    controller = create_xray_gui(
        parameter_domain(), show=False, render_policy=XRayRenderPolicy(render_dpi=40)
    )
    try:
        revision = controller.domain.revision
        with pytest.raises((TypeError, ValueError)):
            getattr(controller, method)(index, *args)
        np.testing.assert_allclose(controller.domain.get_design_box(), [[0, 0], [1, 1]], atol=1e-12)
        np.testing.assert_allclose(
            controller.domain.get_design_space(), [[0, 0], [1, 1]], atol=1e-12
        )
        np.testing.assert_allclose(controller.domain.get_design_parameters(), [0.25], atol=1e-12)
        assert controller.domain.quantities_of_interest[0].upper == pytest.approx(0.5)
        assert controller.domain.quantities_of_interest[0].active
        assert controller.domain.revision == revision
        assert controller.ready
    finally:
        controller.close()
