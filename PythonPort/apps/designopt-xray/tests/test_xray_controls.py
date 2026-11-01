# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check X-Ray sliders, checkboxes, bound dragging, and programmatic record setters.

Each control edits the domain records. A rejected edit must leave every record unchanged, and
a control must edit only the record that it shows. Mouse gestures use canvas events at data
coordinates, so the tests do not depend on pixel positions.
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

from designopt.sso.xray import QuantityOfInterest, XRayDomain, XRaySession
from designopt.xray import XRayRenderPolicy, create_xray_gui


def test_controller_widgets_attach_to_its_owned_figure(tmp_path: Path) -> None:
    """Bounds controls belong to the controller figure and show the current solution box.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each slider represents its domain variable's current solution interval. Figure ownership
    keeps independent controllers from sharing controls.

    Regression: bounds controls attaching to another figure or showing stale box values.
    """
    controller = editing_controller(tmp_path)
    try:
        assert (0, 1) in controller.axes
        for slider, variable in zip(controller.sliders, controller.domain.variables, strict=True):
            assert slider.ax.figure is controller.figure
            assert_allclose(slider.val, [variable.box_lower, variable.box_upper], atol=1e-12)
    finally:
        controller.close()


def test_slider_edit_requires_refresh_before_sample_selection(tmp_path: Path) -> None:
    """Changing bounds makes old samples historical until refresh evaluates the edited domain.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A bound edit changes the model-input configuration. Earlier samples remain historical
    until projection evaluation accepts the new configuration.

    Regression: slider edits allowing selection from historical projection samples.
    """
    controller = editing_controller(tmp_path)
    try:
        controller.sliders[0].set_val((3, 7))
        assert_allclose(controller.domain.solution_box.as_array()[:, 0], [3, 7], atol=1e-12)
        displayed = " ".join(artist.get_text() for artist in controller.figure.texts)
        assert "Inputs changed since the last plot update" in displayed
        assert "Press Update plot to evaluate them" in displayed
        assert controller.select_nearest((0, 1), 0, 0) is None
        controller.refresh()
        displayed = " ".join(artist.get_text() for artist in controller.figure.texts)
        assert "Inputs unchanged since the last plot update" in displayed
        selected = controller.select_nearest((0, 1), 0, 0)
        assert selected is not None
        assert controller.runtime.selected_values is not None
        assert_allclose(selected, controller.runtime.selected_values, atol=1e-12)
    finally:
        controller.close()


def test_discard_without_optimization_reports_a_warning_and_keeps_current_samples() -> None:
    """An empty discard reports its outcome without changing the plot evidence.

    The test takes no inputs and returns None. It prevents a success signal when no
    optimization result existed. It also checks that the status warning stays separate from
    plot freshness.
    """
    controller = create_xray_gui(
        zero_measure_domain(), show=False, render_policy=XRayRenderPolicy(render_dpi=40)
    )
    try:
        retained = controller.runtime.projection_result
        controller.discard_optimization()
        assert controller.runtime.projection_result is retained
        assert controller.ready
        displayed = " ".join(artist.get_text() for artist in controller.figure.texts)
        assert "Warning: Nothing discarded" in displayed
        assert "Inputs unchanged since the last plot update" in displayed
    finally:
        controller.close()


def test_rebuilt_controls_use_updated_design_space_and_qoi_state(tmp_path: Path) -> None:
    """Rebuilt controls accept expanded bounds and update the active requirement.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Slider endpoints come from the current design space. Requirement checkboxes must remain
    bound to the current domain records.

    Regression: rebuilt sliders retaining old ranges or checkboxes editing stale requirement state.
    """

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
    """A press/motion/release gesture changes the chosen lower endpoint.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Data coordinates determine the gesture, so the expected motion is independent of pixel
    resolution.

    Regression: canvas drag gestures failing to move the selected lower box endpoint.
    """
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
        assert controller.active_job is None
        assert not runtime.is_current("projection")
    finally:
        controller.close()


def test_boundary_patches_honor_domain_patch_configuration(tmp_path: Path) -> None:
    """patch_relative_width/patch_alpha/patch_options drive the rendered patches.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A relative half-width of 0.2 gives full patch width 0.4 times the variable span.

    Regression: boundary hit detection ignoring configured patch width or rendering options.
    """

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
    """A y-coordinate in different units cannot edit an x boundary.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The panels use different variable scales. A drag started on one axis cannot interpret
    another panel's coordinates as its bound.

    Regression: cross-panel drag motion applying coordinates with unrelated physical units.
    """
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
            controller.domain.solution_box.as_array()[:, 0], [-0.5, 0.5], atol=1e-12
        )
    finally:
        controller.close()


def test_render_failure_preserves_valid_drag_controls_and_recovers() -> None:
    """A rejected scatter style cannot leave invalid plotted boundaries in the live controller.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A rejected artist style must not leave invalid boundary handles. A successful redraw
    restores controls from retained valid geometry.

    Regression: a failed render leaving stale boundary artists that corrupt later drags.
    """
    controller = create_xray_gui(mixed_unit_domain(), show=False)
    try:
        controller.domain.configure({"plot_options_valid": {"invalid_artist_option": 1}})
        controller.refresh(evaluate=False)
        assert controller.last_error is not None
        controller.domain.configure({"plot_options_valid": {}})
        controller.refresh()
        assert controller.ready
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
            controller.domain.solution_box.as_array()[:, 0], [-0.4, 0.5], atol=1e-12
        )
    finally:
        controller.close()


def test_setter_then_other_checkbox_preserves_both_model_edits() -> None:
    """A stale checkbox cannot undo a prior programmatic activation edit.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Checkbox callbacks update one requirement at a time. Their local display state cannot
    replace other current model records.

    Regression: stale checkbox state undoing a prior programmatic requirement edit.
    """
    controller = create_xray_gui(mixed_unit_domain(), show=False)
    try:
        controller.set_qoi_active(0, False)
        assert controller.qoi_checkboxes is not None
        controller.qoi_checkboxes.set_active(1)
        assert [item.active for item in controller.domain.quantities_of_interest] == [
            False,
            False,
        ]
    finally:
        controller.close()


def test_duplicate_qoi_labels_toggle_the_clicked_requirement() -> None:
    """Checkbox positions remain aligned when display labels are identical.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Display labels are not unique record identifiers. Checkbox position identifies the
    second requirement even when both labels match.

    Regression: duplicate display labels routing a checkbox edit to the wrong requirement.
    """
    domain = zero_measure_domain()

    def unit_measures(samples: np.ndarray) -> np.ndarray:
        """Return two unit raw quantities for the duplicate-label control test.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        np.ndarray
            A floating response matrix with shape (len(samples),2), filled with one.

        Notes
        -----
        Both quantities exceed their zero upper limits, so labels cannot distinguish the
        corresponding checkbox records.
        """
        return np.ones((len(samples), 2))

    domain.evaluator = unit_measures
    domain.set_quantities_of_interest(
        (
            QuantityOfInterest("q1", upper=0, display_name="duplicate"),
            QuantityOfInterest("q2", upper=0, display_name="duplicate"),
        )
    )
    controller = create_xray_gui(domain, show=False)
    try:
        retained = controller.runtime.projection_result
        assert controller.qoi_checkboxes is not None
        controller.qoi_checkboxes.set_active(1)
        assert [item.active for item in domain.quantities_of_interest] == [True, False]
        assert controller.active_job is None
        assert controller.runtime.projection_result is retained
        assert not controller.runtime.is_current("projection")
    finally:
        controller.close()


def test_controller_setters_preserve_valid_state_after_rejected_edits(tmp_path: Path) -> None:
    """Programmatic setters preserve valid domain state after rejected edits.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Normalized evaluators own acceptance, so raw-measure limit changes are invalid.

    Regression: rejected programmatic edits corrupting domain limits or other valid state.
    """
    controller = editing_controller(tmp_path)
    domain, runtime = controller.domain, controller.runtime
    try:
        controller.set_solution_box(0, 3.0, 7.0)
        assert_allclose(domain.solution_box.as_array()[:, 0], [3.0, 7.0])
        controller.set_design_space(0, -1.0, 11.0)
        assert_allclose(domain.design_space.as_array()[:, 0], [-1.0, 11.0])
        with pytest.raises(ValueError, match="solution box"):
            controller.set_design_space(0, 4.0, 6.0)
        with pytest.raises(ValueError, match="normalized-deficit"):
            controller.set_qoi_limits(0, -2.0, 2.0)
        quantity = domain.quantities_of_interest[0]
        assert (quantity.lower, quantity.upper) == (-1.0, 0.5)
        with pytest.raises(ValueError, match="normalized-deficit"):
            controller.set_qoi_limits(0, 3.0, 2.0)
        controller.set_parameter(0, 5.0)
        assert domain.parameters[0].value == pytest.approx(5.0)
        controller.set_qoi_active(0, False)
        assert not domain.quantities_of_interest[0].active
        controller.set_qoi_active(0, True)
        assert controller.refresh(evaluate=False) == runtime.projections
    finally:
        controller.close()


def test_paired_limit_failure_preserves_prior_interval() -> None:
    """An invalid upper limit cannot commit a new lower limit.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A limit pair is one validated edit. Rejecting its nonfinite upper value must prevent the
    lower value from committing.

    Regression: an invalid upper limit partially committing a new lower limit.
    """
    domain = zero_measure_domain()
    before = domain.quantities_of_interest
    controller = create_xray_gui(domain, show=False)
    try:
        with pytest.raises(ValueError):
            controller.set_qoi_limits(0, -2, np.nan)
        assert domain.quantities_of_interest == before
    finally:
        controller.close()


@pytest.mark.parametrize(
    ("method", "index", "args"),
    [
        ("set_parameter", -1, (0.9,)),
        ("set_parameter", 99, (0.9,)),
        ("set_parameter", True, (0.9,)),
        ("set_parameter", 0.5, (0.9,)),
        ("set_solution_box", 99, (0.1, 0.9)),
        ("set_design_space", 99, (-1, 2)),
        ("set_qoi_limits", 99, (-1, 2)),
        ("set_qoi_active", 99, (False,)),
    ],
)
def test_public_record_setters_reject_invalid_indices_without_changing_state(
    method: str, index: int | float, args: tuple[float | bool, ...]
) -> None:
    """Invalid record indices raise and change no record.

    Parameters
    ----------
    method : str
        Public controller record-setter name selected for invalid-index rejection.
    index : int | float
        Deliberately invalid record index: negative, out of range, Boolean, or fractional.
    args : tuple[float | bool, ...]
        Otherwise valid numeric or Boolean setter arguments following the invalid index.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    One setter shows the four index rules. The invalid indices are a negative index (Python
    would read -1 as the last record), an index beyond the records, a Boolean, and a
    fraction. Every other setter rejects one index beyond its records. This shows that each
    setter checks its index.

    Regression: invalid record indices editing the last or an unintended record.
    """
    controller = create_xray_gui(
        parameter_domain(), show=False, render_policy=XRayRenderPolicy(render_dpi=40)
    )
    try:
        revision = controller.domain.revision
        with pytest.raises((TypeError, ValueError)):
            getattr(controller, method)(index, *args)
        np.testing.assert_allclose(
            controller.domain.solution_box.as_array(), [[0, 0], [1, 1]], atol=1e-12
        )
        np.testing.assert_allclose(
            controller.domain.design_space.as_array(), [[0, 0], [1, 1]], atol=1e-12
        )
        assert controller.domain.parameters[0].value == pytest.approx(0.25)
        assert controller.domain.quantities_of_interest[0].upper == pytest.approx(0.5)
        assert controller.domain.quantities_of_interest[0].active
        assert controller.domain.revision == revision
        assert controller.ready
    finally:
        controller.close()
