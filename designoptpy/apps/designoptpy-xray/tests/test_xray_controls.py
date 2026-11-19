# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check X-Ray sliders, text fields, checkboxes, bound dragging, and programmatic record setters.

Each control edits the domain records. A rejected edit must leave every record unchanged, and
a control must edit only the record that it shows. Input edits leave projections historical until
Update Plot; display-only edits, such as a color or a save path, keep the current numeric evidence.
Mouse gestures use canvas events at data coordinates, so the tests do not depend on pixel positions.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Event, get_ident

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent, ResizeEvent
from matplotlib.patches import Rectangle, StepPatch
from numpy.testing import assert_allclose
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QWidget
from xray_domains import (
    RadialDeficits,
    constant_measure_domain,
    displayed_text,
    editing_controller,
    finish_field_edit,
    metadata_variables,
    mixed_unit_domain,
    parameter_domain,
    press_mouse_sequence,
    zero_measure_domain,
)

from designoptpy.core import DesignEvaluation
from designoptpy.sso.xray import (
    DesignParameter,
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRaySampleData,
    XRaySession,
)
from designoptpy.xray import XRayController, XRayRenderPolicy, create_xray_gui
from designoptpy.xray._widgets import RangeSlider, _contrast_with_white
from designoptpy.xray._window import layout_choices, projection_grid


def test_sliders_show_the_current_solution_box(tmp_path: Path) -> None:
    """Each slider shows the design space and the solution box of its variable.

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
    Each slider represents its domain variable's current solution interval.

    Regression: bounds controls showing stale box values.
    """
    controller = editing_controller(tmp_path)
    try:
        assert (0, 1) in controller.axes
        sliders = controller.window.sliders
        for slider, variable in zip(sliders, controller.domain.variables, strict=True):
            assert slider.limits() == (variable.lower, variable.upper)
            assert slider.values() == (variable.box_lower, variable.box_upper)
    finally:
        controller.close()


def test_slider_edit_marks_samples_historical_until_refresh(tmp_path: Path) -> None:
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
    A bound edit changes the inputs of the projections, because new bounds draw other
    samples. The notice asks for Update Plot until projection evaluation accepts the new
    inputs. Selection after a bound edit is checked in ``test_xray_selection.py``.

    Regression: a slider edit that leaves the notice reporting current samples.
    """
    controller = editing_controller(tmp_path)
    try:
        controller.window.sliders[0].values_changed.emit(3.0, 7.0)
        assert_allclose(controller.domain.solution_box.as_array()[:, 0], [3, 7], atol=1e-12)
        displayed = displayed_text(controller)
        assert "Inputs changed since the last plot update" in displayed
        assert "Press Update Plot to evaluate the new inputs" in displayed
        assert not controller.ready
        controller.refresh()
        displayed = displayed_text(controller)
        assert "Inputs unchanged since the last plot update" in displayed
        assert controller.ready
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
        displayed = displayed_text(controller)
        assert "Warning: Nothing discarded" in displayed
        assert "Inputs unchanged since the last plot update" in displayed
    finally:
        controller.close()


def test_controls_use_updated_design_space_and_qoi_state(tmp_path: Path) -> None:
    """Controls accept expanded bounds and update the active requirement.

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

    Regression: sliders retaining old ranges or checkboxes editing stale requirement state.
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
        slider = controller.window.sliders[0]
        assert_allclose(slider.limits(), [first.lower - 0.5, first.upper + 0.5], atol=1e-12)
        slider.values_changed.emit(first.box_lower, first.upper + 0.25)
        assert domain.variables[0].box_upper == pytest.approx(first.upper + 0.25)
        controller.window.active_checkboxes[0].setChecked(False)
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
        pair = next(iter(controller.axes))
        lower = domain.variables[pair[0]].box_lower
        press_mouse_sequence(controller, pair, [(lower, 0.0), (lower + 0.25, 0.0)])
        # Matplotlib reports whole pixels, so the coordinate holds up to one pixel of rounding.
        one_pixel = (
            1.5 * np.ptp(controller.axes[pair].get_xlim()) / controller.axes[pair].bbox.width
        )
        moved = domain.variables[pair[0]].box_lower
        assert moved == pytest.approx(lower + 0.25, abs=one_pixel)
        assert controller.active_job is None
        assert not runtime.is_current("projection")
        assert float(controller.window.box_fields[pair[0]][0].text()) == moved
    finally:
        controller.close()


def test_press_selects_only_on_the_values_tab_and_never_drags_there(tmp_path: Path) -> None:
    """The Inspect tab turns every press into a selection, also on a bound line.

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
    One tab decides the meaning of a press, so a press near a bound cannot be read two ways.

    Regression: a selection gesture moving a bound, or a drag gesture changing the selection.
    """
    controller = editing_controller(tmp_path)
    domain, runtime = controller.domain, controller.runtime
    try:
        pair = next(iter(controller.axes))
        lower = domain.variables[pair[0]].box_lower
        press_mouse_sequence(controller, pair, [(0.0, 0.0)])
        assert runtime.selected_values is None
        controller.window.tabs.setCurrentWidget(controller.window.values_page)
        press_mouse_sequence(controller, pair, [(lower, 0.0), (lower + 0.25, 0.0)])
        assert runtime.selected_values is not None
        assert controller.window.selected_fields[0].text() != "N/A"
        assert domain.variables[pair[0]].box_lower == lower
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
        patch_options={"edgecolor": "red", "facecolor": "yellow"},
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
        # The draggable highlights are animated; the white design-space background is not.
        patch_artists = [
            item for item in axes.patches if isinstance(item, Rectangle) and item.get_animated()
        ]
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
        press_mouse_sequence(
            controller, pair, [(lower + 0.1 * span, 0.0), (lower + 0.2 * span, 0.0)]
        )
        # A Matplotlib mouse event holds whole pixels, so the drag lands within one pixel.
        transform = controller.axes[pair].transData.inverted()
        pixel = abs(transform.transform((1.0, 0.0))[0] - transform.transform((0.0, 0.0))[0])
        assert domain.variables[pair[0]].box_lower == pytest.approx(lower + 0.2 * span, abs=pixel)
    finally:
        controller.close()


def test_drag_over_another_projection_converts_with_the_axes_of_the_press() -> None:
    """A pointer over another projection moves the bound to its limit, in its own units.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The panels use different variable scales. The second panel lies to the right of the first,
    so the lower x bound stops at the upper x bound 0.5. A data coordinate of the second panel
    would read about 150.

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
            controller.domain.solution_box.as_array()[:, 0], [0.5, 0.5], atol=1e-12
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
        press_mouse_sequence(controller, (0, 1), [(-0.5, 150), (-0.4, 150)])
        # A Matplotlib mouse event holds whole pixels, so the drag lands within one pixel.
        transform = controller.axes[(0, 1)].transData.inverted()
        pixel = abs(transform.transform((1.0, 0.0))[0] - transform.transform((0.0, 0.0))[0])
        np.testing.assert_allclose(
            controller.domain.solution_box.as_array()[:, 0], [-0.4, 0.5], atol=pixel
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
        controller.window.active_checkboxes[1].setChecked(False)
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
        controller.window.active_checkboxes[1].setChecked(False)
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


def test_range_slider_handles_stop_at_each_other_and_at_the_limits() -> None:
    """A pointer gesture moves the nearer handle and keeps the interval ordered.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The widget reports each new interval, and it keeps the lower value at or below the upper value.

    Regression: a handle crossing the other handle, leaving the track, or staying silent.
    """
    slider = RangeSlider(0.0, 10.0, 4.0, 6.0)
    slider.resize(244, 50)
    reported: list[tuple[float, float]] = []
    slider.values_changed.connect(lambda lower, upper: reported.append((lower, upper)))
    y = 12
    left = 22
    track = 200
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=QPoint(left + int(0.3 * track), y))
    QTest.mouseMove(slider, QPoint(left + int(0.9 * track), y))
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=QPoint(left + track, y))
    assert_allclose(slider.values(), [6.0, 6.0], atol=1e-12)
    assert reported[-1] == slider.values()
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=QPoint(left + track, y))
    QTest.mouseMove(slider, QPoint(left + 5 * track, y))
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=QPoint(left + 5 * track, y))
    assert_allclose(slider.values(), [6.0, 10.0], atol=1e-12)
    slider.deleteLater()


def test_box_field_moves_a_bound_and_clips_it_with_a_warning(tmp_path: Path) -> None:
    """A typed box bound applies at once, and a value outside its interval moves to the end.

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
    The upper bound is the end of the allowed interval of the lower bound. The status warns,
    because the box then differs from the typed value.

    Regression: an out-of-range box bound being rejected silently or stored unclipped.
    """
    controller = editing_controller(tmp_path)
    domain = controller.domain
    try:
        window = controller.window
        upper = domain.variables[0].box_upper
        finish_field_edit(window.box_fields[0][0], str(upper - 0.5))
        assert domain.variables[0].box_lower == pytest.approx(upper - 0.5)
        assert window.sliders[0].values()[0] == pytest.approx(upper - 0.5)
        finish_field_edit(window.box_fields[0][0], str(upper + 100.0))
        assert domain.variables[0].box_lower == pytest.approx(upper)
        assert float(window.box_fields[0][0].text()) == pytest.approx(upper)
        assert "Warning: Input adjusted" in displayed_text(controller)
    finally:
        controller.close()


def test_space_field_moves_a_box_bound_that_the_new_space_excludes() -> None:
    """A narrowed design space keeps the solution box inside it, as one validated edit.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The box [-0.5, 0.5] lies in the space [-1, 1]. The new upper space bound 0 cuts the box. A
    crossing value keeps the accepted bound.

    Regression: a space edit leaving the box outside the space, or a crossing bound being stored.
    """
    controller = create_xray_gui(mixed_unit_domain(), show=False)
    try:
        window = controller.window
        finish_field_edit(window.space_fields[0][1], "0")
        variable = controller.domain.variables[0]
        assert (variable.upper, variable.box_lower, variable.box_upper) == (0.0, -0.5, 0.0)
        assert window.sliders[0].limits() == (-1.0, 0.0)
        finish_field_edit(window.space_fields[0][1], "-5")
        assert controller.domain.variables[0].upper == 0.0
        assert window.space_fields[0][1].text() == "0"
        assert "Error: Invalid input" in displayed_text(controller)
    finally:
        controller.close()


def test_rejected_text_restores_the_accepted_value_and_equal_text_changes_nothing() -> None:
    """Invalid text returns to the accepted value, and an unchanged field keeps samples current.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Qt reports a finished edit also when the field only loses the focus. Such a report must not
    change the domain revision, because a changed revision marks the samples as historical.

    Regression: invalid field text staying visible, or a focus change invalidating the samples.
    """
    controller = create_xray_gui(mixed_unit_domain(), show=False)
    try:
        window = controller.window
        field = window.box_fields[0][1]
        finish_field_edit(field, "not a number")
        assert field.text() == "0.5"
        assert isinstance(controller.last_error, ValueError)
        finish_field_edit(field, "nan")
        assert field.text() == "0.5"
        finish_field_edit(field, "0.5")
        finish_field_edit(window.space_fields[0][0], "-1")
        finish_field_edit(window.limit_fields[0][1], "1")
        window.active_checkboxes[0].setChecked(True)
        assert controller.ready
    finally:
        controller.close()


class _NormalizedDeficits:
    """Return zero normalized deficits, so the evaluator itself defines acceptance."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return one satisfied deficit per design and zero physical feasibility deficit columns.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        DesignEvaluation
            One zero performance column and a zero-column physical feasibility deficit array.

        Notes
        -----
        Zero lies on the inclusive acceptance boundary, and raw quantity limits cannot
        redefine this normalized evaluator.
        """
        return DesignEvaluation(np.zeros((len(samples), 1)), np.empty((len(samples), 0)))


def test_normalized_evaluator_disables_limit_fields_and_keeps_color_edits() -> None:
    """Normalized deficits define acceptance; display colors remain independent.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The evaluator already defines normalized acceptance. Colors affect display only, so the
    current samples stay current after a color edit.

    Regression: normalized windows offering measure limits or rejecting color edits.
    """
    domain = XRayDomain(
        _NormalizedDeficits(),
        (DesignVariable("x", 0, 1, 0.2, 0.8), DesignVariable("y", 0, 1, 0.2, 0.8)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
    )
    controller = create_xray_gui(domain, show=False)
    try:
        window = controller.window
        assert not window.limit_fields[0][0].isEnabled()
        assert not window.limit_fields[0][1].isEnabled()
        window.color_edited.emit(0, (0.0, 1.0, 0.0))
        assert controller.last_error is None
        assert_allclose(domain.quantities_of_interest[0].violation_color, [0, 1, 0], atol=1e-12)
        assert window.color_swatches[0].color() == (0.0, 1.0, 0.0)
        assert controller.ready
    finally:
        controller.close()


def test_sample_count_edit_waits_for_update_before_worker_evaluation() -> None:
    """A count edit changes inputs without evaluation; Update Plot starts cancellable worker work.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The blocking callback identifies the worker thread only after Update Plot.

    Regression: a field edit evaluating before Update Plot, or that update disabling cancellation.
    """
    started, release, block = Event(), Event(), Event()
    threads = []
    domain = constant_measure_domain()

    def mapping(samples: np.ndarray) -> np.ndarray:
        """Expose controlled execution while supplying a known valid measure.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        np.ndarray
            One constant raw-measure column for each input row.

        Notes
        -----
        Captured events permit the owner thread to cancel while the callback waits up to
        five seconds for release.
        """
        if block.is_set():
            threads.append(get_ident())
            started.set()
            if not release.wait(5):
                raise RuntimeError("test evaluator was not released")
        return np.full((len(samples), 1), 0.25)

    domain.evaluator = mapping
    controller = create_xray_gui(domain, show=False)
    try:
        block.set()
        window = controller.window
        assert window.samples_field is not None
        finish_field_edit(window.samples_field, "3")
        assert not started.is_set()
        assert controller.active_job is None
        assert not controller.runtime.is_current("projection")
        assert domain.number_samples_per_plot == 3
        window.buttons["update"].click()
        assert started.wait(5)
        assert threads and all(identifier != get_ident() for identifier in threads)
        assert controller.active_job is not None
        assert window.buttons["cancel"].isEnabled()
        assert not window.buttons["update"].isEnabled()
        assert not window.tabs.tabBar().isEnabled()
        assert not window.space_fields[0][0].isEnabled()
        assert controller.cancel_background_job()
    finally:
        release.set()
        controller.close()


def test_save_path_edit_preserves_current_evidence_without_model_work(tmp_path: Path) -> None:
    """Changing only the save path neither submits a job nor invalidates projections.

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
    The path changes where evidence is saved. It changes no sampled design, parameter, or
    requirement input.

    Regression: save-path edits triggering evaluations or invalidating current projections.
    """
    calls = []
    domain = constant_measure_domain()

    def mapping(samples: np.ndarray) -> np.ndarray:
        """Record a model invocation without depending on internal call counts.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        np.ndarray
            One raw-measure column equal to 0.25, with one row per sample.

        Notes
        -----
        The call list detects any evaluation caused by a save-path edit without depending on
        startup call counts.
        """
        calls.append(True)
        return np.full((len(samples), 1), 0.25)

    domain.evaluator = mapping
    controller = create_xray_gui(domain, show=False)
    try:
        calls.clear()
        finish_field_edit(controller.window.save_path_field, str(tmp_path))
        assert not calls
        assert controller.active_job is None
        assert controller.ready
        assert controller.runtime.save_directory == tmp_path
    finally:
        controller.close()


def test_close_releases_the_window_and_keeps_engine_evidence() -> None:
    """Closing the controller releases its window while the session keeps its evidence.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The controller owns the window. The engine session owns retained projection evidence
    independently of the window lifecycle.

    Regression: closing retaining controls or destroying reusable engine evidence.
    """
    controller = create_xray_gui(constant_measure_domain(), show=False)
    try:
        assert controller.runtime.session_record()["projection_status"] == "current"
    finally:
        controller.close()
    assert not controller.axes
    assert controller.legend_axes is None
    with pytest.raises(RuntimeError, match="window"):
        _ = controller.window
    assert controller.runtime.projections


def test_resized_canvas_is_not_ready_until_a_draw_finishes() -> None:
    """A canvas resize suspends readiness, and a finished draw restores it.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Qt redraws after a resize at the next idle event, and Matplotlib only prints an error of that
    draw. A failed draw must therefore leave ``ready`` False.

    Regression: a failed resize draw leaving a figure reported as ready.
    """
    controller = create_xray_gui(mixed_unit_domain(), show=False)
    try:
        canvas = controller.figure.canvas
        canvas.callbacks.process("resize_event", ResizeEvent("resize_event", canvas))
        assert not controller.ready
        canvas.draw()
        assert controller.ready
    finally:
        controller.close()


def test_evaluator_change_updates_the_meaning_of_limit_fields() -> None:
    """A direct evaluator change disables limit fields that can no longer change results.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    An evaluator with an ``evaluate`` method computes deficits from its own limits, so a limit
    field that stays enabled would accept a value without an effect.

    Regression: equal record counts preserving controls with obsolete meanings.
    """
    domain = zero_measure_domain()
    controller = create_xray_gui(domain, show=False)
    try:
        assert controller.window.limit_fields[0][1].isEnabled()
        domain.evaluator = _NormalizedDeficits()
        controller.refresh(evaluate=False)
        assert not controller.window.limit_fields[0][1].isEnabled()
        before = domain.quantities_of_interest[0].upper
        controller.window.limit_edited.emit(0, 1, "123")
        assert domain.quantities_of_interest[0].upper == before
        assert "Error: Invalid input" in displayed_text(controller)
    finally:
        controller.close()


def test_unchanged_edit_keeps_tabs_and_selected_values_with_hidden_parameters() -> None:
    """Parameters without a field do not rebuild the tabs at each edit.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A model object with an ``evaluate`` method receives no parameter vector, so its window shows
    no parameter field although the domain holds a parameter.

    Regression: an unchanged field edit replacing the selected values with ``N/A``.
    """
    domain = XRayDomain(
        _NormalizedDeficits(),
        (DesignVariable("x", 0, 1, 0.2, 0.8), DesignVariable("y", 0, 1, 0.2, 0.8)),
        (QuantityOfInterest("q", upper=0.5),),
        (DesignParameter("p", 0.25),),
        number_samples_per_plot=2,
    )
    controller = create_xray_gui(domain, show=False)
    try:
        window = controller.window
        field = window.box_fields[0][0]
        assert controller.select_nearest((0, 1), 0.5, 0.5) is not None
        shown = window.selected_fields[0].text()
        assert shown != "N/A"
        finish_field_edit(field, field.text())
        assert window.box_fields[0][0] is field
        assert window.selected_fields[0].text() == shown
        assert controller.ready
    finally:
        controller.close()


def test_drag_against_the_design_space_edge_keeps_samples_current() -> None:
    """A bound that cannot move further changes nothing, so the samples stay current.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The lower x bound starts at the lower design-space bound. A drag outward clamps to the same
    value, so the domain revision must stay.

    Regression: a clamped drag making unchanged evidence historical.
    """
    domain = mixed_unit_domain()
    domain.set_solution_box(domain.design_space)
    controller = create_xray_gui(domain, show=False)
    try:
        revision = domain.revision
        press_mouse_sequence(controller, (0, 1), [(-1.0, 150), (-1.0, 150)])
        assert domain.revision == revision
        assert controller.ready
    finally:
        controller.close()


def test_rejected_source_mode_leaves_the_color_unchanged() -> None:
    """A window that rejects a changed source mode does not store a new color.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A window keeps the source mode that it opened with, so it rejects every later edit.

    Regression: a color edit changing the domain and then reporting a rejection.
    """
    domain = zero_measure_domain()
    controller = create_xray_gui(domain, show=False)
    try:
        before = domain.quantities_of_interest[0].violation_color
        controller.domain.configure(
            evaluator=None,
            sample_data=XRaySampleData(
                np.array([[0.5, 0.5]]),
                np.array([[0.0]]),
                variable_names=tuple(item.name for item in domain.variables),
                quantity_names=tuple(item.name for item in domain.quantities_of_interest),
            ),
        )
        controller.window.color_edited.emit(0, (0.0, 1.0, 0.0))
        assert domain.quantities_of_interest[0].violation_color == before
        assert isinstance(controller.last_error, ValueError)
    finally:
        controller.close()


def test_record_change_rebuilds_tabs_without_old_selected_values() -> None:
    """A changed QoI list rebuilds its controls and shows no value of the old records.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Selected values have positions, so a value of a removed record would otherwise appear under
    the label of the next record. Separate groups in the tab signature detect a QoI that replaces
    a parameter with the same display text.

    Regression: a selected value under the wrong label, or missing controls for a new QoI.
    """
    domain = parameter_domain()
    controller = create_xray_gui(domain, show=False)
    try:
        assert controller.select_nearest((0, 1), 0.25, 0.25) is not None
        assert controller.window.selected_fields[0].text() != "N/A"
        domain.set_system_parameters(())
        domain.evaluator = constant_measure_domain().evaluator
        domain.set_quantities_of_interest(
            (*domain.quantities_of_interest, QuantityOfInterest("p", upper=1))
        )
        controller.refresh(evaluate=False)
        window = controller.window
        assert len(window.limit_fields) == 2
        assert {field.text() for field in window.selected_fields} == {"N/A"}
    finally:
        controller.close()


def test_bound_moves_redraw_the_same_pixels_as_a_full_redraw(tmp_path: Path) -> None:
    """A bound move redraws only the changed projections and still matches a full redraw.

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
    A slider move redraws only the overlays of the projections that show the moved variable.
    It restores the kept pixels of those projections and draws their box lines again.

    Regression: a partial pixel restore at the wrong rows or offset, which leaves old box lines
    or copies another part of the canvas into a projection.
    """
    controller = editing_controller(tmp_path)
    try:
        canvas = controller.figure.canvas
        canvas.draw()
        for upper in (7.5, 7.0, 6.0):
            controller.window.sliders[0].values_changed.emit(2.0, upper)
        moved = np.asarray(canvas.buffer_rgba()).copy()
        canvas.draw()
        np.testing.assert_array_equal(moved, np.asarray(canvas.buffer_rgba()))
    finally:
        controller.close()


def test_locked_labels_and_slider_ticks_keep_a_readable_contrast(tmp_path: Path) -> None:
    """Labels and slider ticks stay readable while a job locks the controls.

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
    A running job disables the tabs, but the user still reads the variable names, units, row
    labels, and slider ticks. Each disabled text must keep a contrast ratio of at least 4.5:1
    against white, the level that the Web Content Accessibility Guidelines (WCAG) require for
    normal text.

    Regression: a disabled text color that does not reach the labels, for example because Qt
    does not pass a window palette down through widgets that have a style sheet. The labels then
    use the light style default of about 1.9:1.
    """
    controller = editing_controller(tmp_path)
    try:
        window = controller.window
        window.set_controls_enabled(False)
        widgets: list[QWidget] = [*window.tabs.findChildren(QLabel), *window.sliders]
        assert window.sliders
        for widget in widgets:
            widget.ensurePolished()
            assert not widget.isEnabled()
            color = widget.palette().color(
                QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText
            )
            assert _contrast_with_white(color) >= 4.5, (widget.objectName(), color.name())
    finally:
        controller.close()


def test_selected_sample_marker_uses_its_own_requirement_with_repeated_violation_texts() -> None:
    """The selection shows the color of the selected sample's requirement, not of a namesake.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Two requirements share one violation text but have different colors. Every sample meets
    the first requirement and violates the second, so a selected sample belongs to the second
    class and its marker must use the second color.

    Regression: finding the marker of the selected class by its legend text, which then shows
    the color of the first requirement with the same text.
    """
    domain = zero_measure_domain()

    def second_violated(samples: np.ndarray) -> np.ndarray:
        """Return a met first quantity and a violated second quantity for every sample.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row.

        Returns
        -------
        np.ndarray
            Floating matrix with shape (len(samples), 2): zeros, then ones.
        """
        return np.column_stack((np.zeros(len(samples)), np.ones(len(samples))))

    domain.evaluator = second_violated
    domain.set_quantities_of_interest(
        (
            QuantityOfInterest("q1", upper=0, violation_text="violated", violation_color=(1, 0, 0)),
            QuantityOfInterest("q2", upper=0, violation_text="violated", violation_color=(0, 0, 1)),
        )
    )
    controller = create_xray_gui(domain, show=False)
    try:
        pair = next(iter(controller.axes))
        assert controller.select_nearest(pair, 0.0, 0.0) is not None
        marker = controller._selected_marker
        assert marker is not None
        assert marker[1] == "#0000ff"
    finally:
        controller.close()


def test_layout_box_offers_fixed_counts_up_to_the_configured_maximum() -> None:
    """The layout box offers fixed counts up to the configured maximum, then the matrix view.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The fixed counts stop at ``maximum_number_of_plots_per_row`` and at the projection count,
    so many projections do not give a long list of narrow layouts. A fixed count places exactly
    that many projections per row.

    Regression: a layout box with one choice per projection, or without the fixed counts.
    """
    assert [rule for _, rule, _ in layout_choices(10, 4, 2)] == [
        "auto",
        "all",
        1,
        2,
        3,
        4,
        "matrix",
    ]
    assert [rule for _, rule, _ in layout_choices(2, 4)] == ["auto", "all", 1, 2]
    assert projection_grid(10, 4, 1000.0, 700.0, 3)[:2] == (4, 3)


def _three_variable_controller(tmp_path: Path, **options: object) -> XRayController:
    """Create a hidden controller of three variables that shows the first pair only.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for the save folder.
    **options : object
        Further XRayDomain options, such as ``initial_view``.

    Returns
    -------
    XRayController
        Controller after its first evaluation. The caller closes it.
    """
    variables = tuple(DesignVariable(name, 0, 1, 0.2, 0.8) for name in ("a", "b", "c"))
    domain = XRayDomain(
        RadialDeficits(),
        variables,
        (QuantityOfInterest("q", upper=0.0),),
        desired_pairs=((0, 1),),
        number_samples_per_plot=12,
        **options,
    )
    runtime = XRaySession(domain, save_directory=tmp_path)
    return create_xray_gui(domain, runtime, show=False, rng=np.random.default_rng(5))


# Every ordered pair of three variables in matrix order: row i has variable i on the y axis.
_MATRIX_PAIRS = [(1, 0), (2, 0), (0, 1), (2, 1), (0, 2), (1, 2)]


def test_matrix_view_evaluates_missing_pairs_and_returns_to_the_earlier_projections(
    tmp_path: Path,
) -> None:
    """The matrix view evaluates its missing pairs once; leaving it restores the earlier plots.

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
    The normal view shows one pair, so the matrix view of three variables needs new samples.
    Its transposed pairs reuse the samples of their pairs. A change back to the normal view
    and then to the matrix view again shows the earlier results without a job.

    Regression: a matrix view without its missing pairs, a normal view that keeps the matrix
    pairs after the change back, or a view change that evaluates retained pairs again.
    """
    controller = _three_variable_controller(tmp_path)
    try:
        normal = controller.runtime.projection_result
        box = controller.window.plot_size_box
        box.setCurrentIndex(box.findData("matrix"))
        handle = controller.active_job
        assert handle is not None
        assert controller.job_service.wait(handle, 5)
        controller.poll_jobs()
        matrix = controller.runtime.projection_result
        assert matrix is not None
        assert list(controller.axes) == _MATRIX_PAIRS
        assert [item.dimensions for item in matrix.projections] == _MATRIX_PAIRS
        assert matrix.work_plan.reused_pair_count == 3
        assert controller.ready
        box.setCurrentIndex(box.findData("auto"))
        assert controller.active_job is None
        assert controller.runtime.projection_result is normal
        assert list(controller.axes) == [(0, 1)]
        assert controller.ready
        box.setCurrentIndex(box.findData("matrix"))
        assert controller.active_job is None
        assert controller.runtime.projection_result is matrix
        assert box.currentData() == "matrix"
    finally:
        controller.close()


def test_initial_matrix_view_evaluates_the_matrix_pairs_at_start(tmp_path: Path) -> None:
    """The initial_view option starts the window in the matrix view with one evaluation.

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
    A session that starts in the matrix view evaluates the matrix pairs directly, so it does
    not first evaluate the normal view.

    Regression: an initial view option that the window ignores.
    """
    controller = _three_variable_controller(tmp_path, initial_view="matrix")
    try:
        result = controller.runtime.projection_result
        assert result is not None
        assert [item.dimensions for item in result.projections] == _MATRIX_PAIRS
        assert list(controller.axes) == _MATRIX_PAIRS
        assert controller.window.plot_size_box.currentData() == "matrix"
        assert controller.ready
    finally:
        controller.close()


def test_matrix_view_aligns_each_variable_in_one_row_and_one_column(tmp_path: Path) -> None:
    """The matrix view places every projection of one variable in one row or one column.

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
    In a scatterplot matrix, pair ``(j, i)`` lies in row ``i`` and column ``j``, so the
    projections with one horizontal variable share their left edge, and the projections with
    one vertical variable share their bottom edge. Each variable has its own column and row.

    Regression: a matrix whose columns mix horizontal variables, so a reader cannot compare a
    column at one axis scale.
    """
    controller = _three_variable_controller(tmp_path, initial_view="matrix")
    try:
        lefts: dict[int, set[float]] = {}
        bottoms: dict[int, set[float]] = {}
        for (column, row), axes in controller.axes.items():
            position = axes.get_position()
            lefts.setdefault(column, set()).add(round(position.x0, 6))
            bottoms.setdefault(row, set()).add(round(position.y0, 6))
        assert all(len(values) == 1 for values in (*lefts.values(), *bottoms.values()))
        assert len({next(iter(values)) for values in lefts.values()}) == 3
        assert len({next(iter(values)) for values in bottoms.values()}) == 3
    finally:
        controller.close()


def test_reverted_bound_returns_the_notice_to_unchanged_inputs(tmp_path: Path) -> None:
    """Reverting a changed row returns the input notice to unchanged inputs.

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
    The row revert restores the bounds of the last plot update, so the plot shows the current
    inputs again and needs no update.

    Regression: a notice that kept reporting changed inputs after the revert.
    """
    controller = editing_controller(tmp_path)
    try:
        controller.window.sliders[0].values_changed.emit(3.0, 7.0)
        assert "Inputs changed since the last plot update" in displayed_text(controller)
        controller.window.row_revert_requested.emit(0, True)
        assert "Inputs unchanged since the last plot update" in displayed_text(controller)
        assert controller.runtime.is_current("projection")
    finally:
        controller.close()


def test_update_option_reuses_the_unchanged_pairs_after_a_box_edit(tmp_path: Path) -> None:
    """The Update Options menu turns on the copy of projections whose sampling box is unchanged.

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
    The window shows the pairs ``(0, 1)`` and ``(0, 2)``. A box edit of variable ``a`` leaves
    the sampling box of both pairs unchanged, because each samples ``a`` over the design space.
    With the option, the next update therefore copies both pairs and evaluates no model row.

    Regression: a menu toggle that does not reach the domain, marks the samples historical, or
    an update that ignores the option.
    """
    variables = tuple(DesignVariable(name, 0, 1, 0.2, 0.8) for name in ("a", "b", "c"))
    domain = XRayDomain(
        RadialDeficits(),
        variables,
        (QuantityOfInterest("q", upper=0.0),),
        desired_pairs=((0, 1), (0, 2)),
        number_samples_per_plot=12,
    )
    runtime = XRaySession(domain, save_directory=tmp_path)
    controller = create_xray_gui(domain, runtime, show=False, rng=np.random.default_rng(5))
    try:
        first = controller.runtime.projection_result
        assert first is not None
        action = controller.window.update_options["reuse_unchanged_projections"]
        action.trigger()
        assert controller.domain.reuse_unchanged_projections
        assert controller.runtime.is_current("projection")
        records = list(controller.domain.variables)
        records[0] = replace(records[0], box_upper=0.7)
        controller.domain.set_design_variables(records)
        controller.window.buttons["update"].click()
        handle = controller.active_job
        assert handle is not None
        assert controller.job_service.wait(handle, 5)
        controller.poll_jobs()
        second = controller.runtime.projection_result
        assert second is not None and second is not first
        assert second.work_plan.copied_pair_count == 2
        assert second.work_plan.evaluation_count == 0
        assert second.reused[0].pairs == ((0, 1), (0, 2))
        assert "keep the samples of the last update" in displayed_text(controller)
    finally:
        controller.close()


def test_relabel_command_labels_the_shown_samples_for_a_new_limit_without_a_job() -> None:
    """Relabel makes the shown samples current after a limit edit, with no model run.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Every raw measure is 0.25. The upper limit 0.2 makes every shown sample bad, so the
    relabeled projection must have no good row and the same samples as before.

    Regression: a Relabel command that starts a model job, keeps the old labels, or leaves
    the plot marked historical.
    """
    controller = create_xray_gui(constant_measure_domain(), show=False)
    try:
        first = controller.runtime.projection_result
        assert first is not None
        quantity = controller.domain.quantities_of_interest[0]
        controller.domain.set_quantities_of_interest([replace(quantity, upper=0.2)])
        controller.window.buttons["relabel"].click()
        assert controller.active_job is None
        second = controller.runtime.projection_result
        assert second is not None and second.relabel is not None
        np.testing.assert_array_equal(second.projections[0].samples, first.projections[0].samples)
        assert not np.any(second.projections[0].is_good)
        assert controller.runtime.is_current("projection")
        assert "Plot relabeled" in displayed_text(controller)
    finally:
        controller.close()


def test_matrix_diagonal_shows_the_good_share_along_its_variable(tmp_path: Path) -> None:
    """The diagonal tile of a variable shows where along it the designs are good.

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
    The model accepts a design when its first variable ``a`` is at most one half, whatever the
    other variables. The class-share profile along ``a`` must therefore show a good share of
    100 % in every interval below one half and 0 % in every interval above it.

    Regression: a diagonal profile that mixes the samples of other variables, counts samples
    outside the box, or stacks the shares in the wrong order.
    """

    class LowA:
        """Accept designs whose first coordinate is at most one half."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the normalized deficit ``a - 0.5`` and no physical columns.

            Parameters
            ----------
            samples : np.ndarray
                Finite real design matrix with one sample per row and three columns.

            Returns
            -------
            DesignEvaluation
                One performance deficit column, positive (bad) at ``a > 0.5``, and zero
                physical feasibility columns.
            """
            return DesignEvaluation(samples[:, :1] - 0.5, np.empty((len(samples), 0)))

    variables = tuple(DesignVariable(name, 0, 1, 0.2, 0.8) for name in ("a", "b", "c"))
    domain = XRayDomain(
        LowA(),
        variables,
        (QuantityOfInterest("q", upper=0.0),),
        number_samples_per_plot=600,
        initial_view="matrix",
    )
    controller = create_xray_gui(domain, show=False, rng=np.random.default_rng(5))
    try:
        (profile,) = [
            axes
            for axes in controller.figure.axes
            if axes.get_visible() and axes.get_title().startswith("Class share along a")
        ]
        good = next(item for item in profile.patches if isinstance(item, StepPatch))
        shares, edges, baseline = good.get_data()
        assert_allclose(np.asarray(baseline), 0.0)
        below = edges[1:] <= 0.5
        above = edges[:-1] >= 0.5
        assert below.any() and above.any()
        assert_allclose(np.asarray(shares)[below], 1.0)
        assert_allclose(np.asarray(shares)[above], 0.0)
    finally:
        controller.close()


def test_matrix_upper_triangle_shows_shares_and_lower_triangle_shows_samples(
    tmp_path: Path,
) -> None:
    """The matrix shows samples below the diagonal and class-share cells above it.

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
    Pair ``(j, i)`` lies in row ``i`` and column ``j``. A tile above the diagonal (``j > i``)
    shows share cells and hides its markers; a tile below it shows its markers. The upper
    triangle therefore adds the regional shares instead of repeating the lower triangle with
    the axes swapped.

    Regression: an upper triangle that mirrors the lower one, or a lower triangle without
    samples.
    """
    controller = _three_variable_controller(tmp_path, initial_view="matrix")
    try:
        for (column, row), axes in controller.axes.items():
            shares = [item for item in axes.patches if item.get_label() == "_share"]
            markers = [
                item for item in axes.collections if item.get_visible() and len(item.get_offsets())
            ]
            if column > row:
                assert shares and not markers
            else:
                assert markers and not shares
    finally:
        controller.close()
