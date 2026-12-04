# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check X-Ray nearest-sample selection: shown coordinates, quantities, and cached evidence.

Also check independent row storage and suppression while samples are stale or replaced.
"""

from __future__ import annotations

from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from PySide6.QtWidgets import QLabel
from xray_domains import (
    mixed_unit_domain,
    parameter_domain,
    parameter_measure,
)

from designoptpy.core import DesignEvaluation
from designoptpy.core.geometry import Box
from designoptpy.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain
from designoptpy.xray import XRayRenderPolicy, create_xray_gui


@pytest.mark.parametrize(
    ("physical", "rejected", "expected_physical"),
    [
        (None, False, "not required"),
        (-1.0, False, "feasible"),
        (1.0, False, "infeasible"),
        (-1.0, True, "unavailable"),
    ],
)
def test_selection_separates_model_response_from_physical_feasibility(
    physical: float | None, rejected: bool, expected_physical: str
) -> None:
    """Selection reports model rejection apart from physical feasibility, never as feasible."""

    class StateEvaluator:
        """Supply constant deficits with independently controlled physical feasibility."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return three performance columns and zero or one physical deficit column."""
            # A rejected response has a positive infinite performance deficit.
            performance = np.full((len(samples), 3), -1.0)
            if rejected:
                performance[:, 0] = np.inf
            physical_deficit = (
                np.empty((len(samples), 0))
                if physical is None
                else np.full((len(samples), 1), physical)
            )
            return DesignEvaluation(performance, physical_deficit)

    domain = _selection_domain(normalized=True)
    domain.evaluator = StateEvaluator()
    controller = create_xray_gui(domain, show=False, render_policy=XRayRenderPolicy(render_dpi=40))
    try:
        assert controller.select_nearest((1, 2), 12.5, 125) is not None
        window = controller.window
        assert window.response_label == "Model response:"
        assert window.response_field.text() == ("rejected" if rejected else "available")
        assert window.feasibility_field.text() == expected_physical
        controller.refresh()
        assert controller.runtime.selected_values is None
        assert not controller.runtime.selected_quantities
        assert window.response_field.text() == "unavailable"
        assert window.feasibility_field.text() == "unavailable"
        assert {field.text() for field in window.selected_fields} == {"N/A"}
    finally:
        controller.close()


def _selection_samples(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
    """Return two fixed designs and ignore ``box``, ``count``, and ``rng``."""
    # Different coordinate scales expose confusion between full-design and projection order.
    return np.array([[0.25, 12.5, 125.0], [0.75, 17.5, 175.0]])


def _selection_measures(samples: np.ndarray) -> np.ndarray:
    """Return the raw quantities ``8 x0``, ``2 x1``, and ``x2 - 100``."""
    # The first fixed design [0.25, 12.5, 125] gives the raw quantities [2, 25, 25].
    return np.column_stack((8 * samples[:, 0], 2 * samples[:, 1], samples[:, 2] - 100))


class _SelectionDeficits:
    """Supply dimensionless deficits with the acceptance boundary at the box midpoint."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return midpoint distances over half widths and no physical feasibility columns."""
        # The first fixed design lies a quarter interval below each midpoint: deficits -0.5.
        deficits = (samples - [0.5, 15, 150]) / [0.5, 5, 50]
        return DesignEvaluation(deficits, np.empty((len(samples), 0)))


def _selection_domain(*, normalized: bool = False) -> XRayDomain:
    """Build a three-variable domain with mixed units that shows only the pair (1, 2).

    Parameters
    ----------
    normalized : bool, optional
        True supplies dimensionless deficits instead of raw measures, with the same units.
    """
    # Shared unit metadata lets tests detect physical units attached to dimensionless deficits.
    return XRayDomain(
        _SelectionDeficits() if normalized else _selection_measures,
        (
            DesignVariable("x", 0, 1, 0, 1, display_name="Width", unit="m"),
            DesignVariable("y", 10, 20, 10, 20, display_name="Chord", unit="cm"),
            DesignVariable("z", 100, 200, 100, 200, display_name="Height", unit="mm"),
        ),
        (
            QuantityOfInterest("mass", upper=4, display_name="Mass", unit="kg"),
            QuantityOfInterest("temperature", upper=30, display_name="Temperature", unit="K"),
            QuantityOfInterest("reserve", upper=50, display_name="Reserve", unit="Pa"),
        ),
        desired_pairs=((1, 2),),
        number_samples_per_plot=2,
        sampling_method=_selection_samples,
    )


def test_later_projection_selection_shows_full_design_and_raw_quantities() -> None:
    """A selection on the pair (1, 2) shows the full design and its raw quantities in order."""
    controller = create_xray_gui(
        _selection_domain(), show=False, render_policy=XRayRenderPolicy(render_dpi=40)
    )
    try:
        selected = controller.select_nearest((1, 2), 12.5, 125)
        assert selected is not None
        # The fields follow the design-variable order, not the order of the clicked pair.
        shown = [float(field.text()) for field in controller.window.selected_fields]
        np.testing.assert_allclose(shown, [0.25, 12.5, 125, 2, 25, 25], atol=1e-12)
        np.testing.assert_allclose(selected, [0.25, 12.5, 125], atol=1e-12)
        np.testing.assert_allclose(
            controller.runtime.selected_quantities["performance_measure"], [2, 25, 25], atol=1e-12
        )
    finally:
        controller.close()


def test_normalized_selection_shows_dimensionless_deficits_and_retains_all_columns() -> None:
    """Selected normalized deficits show no physical units and keep every quantity column."""
    controller = create_xray_gui(
        _selection_domain(normalized=True),
        show=False,
        render_policy=XRayRenderPolicy(render_dpi=40),
    )
    try:
        selected = controller.select_nearest((1, 2), 12.5, 125)
        assert selected is not None
        fields = controller.window.selected_fields
        assert [field.text() for field in fields[3:]] == ["Deficit (dimensionless): -0.5"] * 3
        labels = [label.text() for label in controller.window.values_page.findChildren(QLabel)]
        assert any(label.startswith("Mass") for label in labels)
        assert not any("kg" in label or "[K]" in label for label in labels)
        assert controller.runtime.selected_quantities["performance_measure"] is None
        np.testing.assert_allclose(
            controller.runtime.selected_quantities["performance_deficit"],
            [-0.5, -0.5, -0.5],
            atol=1e-12,
        )
        physical = controller.runtime.selected_quantities["physical_feasibility_deficit"]
        assert isinstance(physical, np.ndarray) and physical.size == 0
    finally:
        controller.close()


def test_nearest_selection_retains_raw_quantity_without_new_evaluation() -> None:
    """Selection shows cached raw quantities and deficits without a new model evaluation."""
    domain = mixed_unit_domain()
    evaluated_rows: list[int] = []

    def observed_evaluator(samples: np.ndarray) -> np.ndarray:
        """Record the number of evaluated rows and return two zero raw quantities per row."""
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
        # Zero raw measures under upper limits of one normalize to deficits of -1.
        np.testing.assert_allclose(
            controller.runtime.selected_quantities["performance_deficit"], [-1, -1], atol=1e-12
        )
    finally:
        controller.close()


def test_returned_selection_and_observer_rows_have_independent_storage() -> None:
    """Writes to a returned or observed row do not change the retained selection or others."""
    controller = create_xray_gui(
        parameter_domain(), show=False, render_policy=XRayRenderPolicy(render_dpi=40)
    )
    observed: list[np.ndarray] = []

    def edit_observer(row: np.ndarray) -> None:
        """Overwrite the delivered row in place before the next observer receives its copy."""
        row[:] = 99

    controller.selection_callbacks.extend((edit_observer, observed.append))
    try:
        returned = controller.select_nearest((0, 1), 0.25, 0.25)
        assert returned is not None
        returned[:] = -10
        np.testing.assert_allclose(controller.runtime.selected_values, [0.25, 0.25], atol=1e-12)
        np.testing.assert_allclose(observed[0], [0.25, 0.25], atol=1e-12)
        np.testing.assert_allclose(
            controller.runtime.selected_quantities["performance_measure"], [0.25], atol=1e-12
        )
    finally:
        controller.close()


def test_canvas_selection_rejects_stale_samples_and_refresh_clears_previous_quantities() -> None:
    """Canvas clicks do not select stale samples, and a refresh clears the old selection."""
    controller = create_xray_gui(
        parameter_domain(), show=False, render_policy=XRayRenderPolicy(render_dpi=40)
    )
    observed: list[np.ndarray] = []
    controller.selection_callbacks.append(observed.append)
    try:
        controller.window.tabs.setCurrentWidget(controller.window.values_page)
        controller.figure.canvas.draw()
        x, y = controller.axes[(0, 1)].transData.transform((0.25, 0.25))
        event = MouseEvent("button_press_event", controller.figure.canvas, x, y, button=1)
        controller.figure.canvas.callbacks.process("button_press_event", event)
        assert observed
        np.testing.assert_allclose(observed[-1], [0.25, 0.25], atol=1e-12)
        observed.clear()
        # A parameter edit changes the model inputs, so the shown samples become stale.
        controller.domain.set_system_parameters(
            [replace(controller.domain.parameters[0], value=0.75)]
        )
        assert not controller.ready
        controller.figure.canvas.callbacks.process("button_press_event", event)
        assert not observed
        assert controller.select_nearest((0, 1), 0.25, 0.25) is None
        controller.refresh()
        assert controller.ready
        assert controller.runtime.selected_values is None
        assert not controller.runtime.selected_quantities
        assert controller.select_nearest((0, 1), 0.25, 0.25) is not None
        np.testing.assert_allclose(
            controller.runtime.selected_quantities["performance_measure"], [0.75], atol=1e-12
        )
    finally:
        controller.close()


def test_canvas_selection_stays_available_after_bound_edits() -> None:
    """Bound edits keep shown samples selectable, with distances in the shown axis spans."""
    controller = create_xray_gui(
        parameter_domain(), show=False, render_policy=XRayRenderPolicy(render_dpi=40)
    )
    observed: list[np.ndarray] = []
    controller.selection_callbacks.append(observed.append)
    try:
        controller.window.tabs.setCurrentWidget(controller.window.values_page)
        controller.figure.canvas.draw()
        controller.domain.set_solution_box([[0.0, 0.0], [1.0, 0.5]])
        variables = list(controller.domain.variables)
        variables[0] = replace(variables[0], upper=100.0)
        controller.domain.set_design_variables(variables)
        assert not controller.ready
        # A bound edit does not change the model values of shown samples. In the shown unit
        # axes, (0.3, 0.55) is nearer (0.25, 0.25); with the edited x length of 100, the y
        # offset alone would decide, and (0.75, 0.75) would be nearer.
        x, y = controller.axes[(0, 1)].transData.transform((0.3, 0.55))
        event = MouseEvent("button_press_event", controller.figure.canvas, x, y, button=1)
        controller.figure.canvas.callbacks.process("button_press_event", event)
        assert observed
        np.testing.assert_allclose(observed[-1], [0.25, 0.25], atol=1e-12)
        np.testing.assert_allclose(
            controller.runtime.selected_quantities["performance_measure"], [0.25], atol=1e-12
        )
    finally:
        controller.close()


def test_public_selection_is_suppressed_while_update_job_is_active() -> None:
    """Selection returns nothing and notifies no observer while an update job runs."""
    started, release = Event(), Event()
    blocked = False

    def measure(samples: np.ndarray, parameters: np.ndarray) -> np.ndarray:
        """Block a requested update until the test releases it, then return the measure."""
        if blocked:
            # The time limit makes an unreleased call fail instead of hanging the suite.
            started.set()
            if not release.wait(5):
                raise TimeoutError("controlled_model_release")
        return parameter_measure(samples, parameters)

    domain = parameter_domain()
    domain.evaluator = measure
    controller = create_xray_gui(domain, show=False, render_policy=XRayRenderPolicy(render_dpi=40))
    observed: list[np.ndarray] = []
    controller.selection_callbacks.append(observed.append)
    try:
        assert controller.select_nearest((0, 1), 0.25, 0.25) is not None
        observed.clear()
        blocked = True
        controller.window.buttons["update"].click()
        assert started.wait(5)
        handle = controller.active_job
        assert handle is not None
        assert controller.select_nearest((0, 1), 0.25, 0.25) is None
        assert not observed
        release.set()
        assert controller.job_service.wait(handle, 5)
        controller.poll_jobs()
        assert controller.ready
        assert controller.runtime.selected_values is None
        assert not controller.runtime.selected_quantities
    finally:
        release.set()
        controller.close()
