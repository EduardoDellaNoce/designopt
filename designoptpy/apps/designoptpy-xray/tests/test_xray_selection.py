# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check nearest-sample selection, its displayed quantities, and its independent storage.

A click selects the nearest current sample in normalized coordinates. The status text shows
the clicked projection coordinates and their quantities with physical units, or dimensionless
deficits for normalized evaluators. Selection never evaluates the model again. It is
suppressed while the displayed samples are being replaced, or after an edit other than a bound.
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
    """Selected cached deficits distinguish model rejection from physical requirements.

    Parameters select one physical deficit or no requirement, and a model rejection flag.
    The test returns None. It protects the separate physical classification and prevents a
    rejected model response from appearing physically feasible.
    """

    class StateEvaluator:
        """Supply constant deficits with independently controlled physical feasibility."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return three performance columns and zero or one physical deficit column.

            Finite sample rows determine the output row count. A rejected response has a
            positive infinite performance deficit. Other performance deficits equal -1.
            """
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
    """Return two literal designs inside the three-variable selection box.

    Parameters
    ----------
    box : Box
        Supplied sampling box, intentionally ignored because this callback returns fixed
        controlled rows.
    count : int
        Requested sample count, ignored because the controlled sampler always returns its
        two literal rows.
    rng : np.random.Generator
        Supplied random generator, intentionally unused by this fixed-row sampler.

    Returns
    -------
    np.ndarray
        The matrix [[0.25,12.5,125],[0.75,17.5,175]].

    Notes
    -----
    Different coordinate scales expose confusion between full-design order and projection
    order. The supplied random generator remains unused because these tests control the
    candidate rows.

    The sampler ignores box, count, and rng to isolate full-design order from projection
    order.
    """
    return np.array([[0.25, 12.5, 125.0], [0.75, 17.5, 175.0]])


def _selection_measures(samples: np.ndarray) -> np.ndarray:
    """Return three raw quantities with manually calculable values for each controlled design.

    Parameters
    ----------
    samples : np.ndarray
        Finite real design matrix with one sample per row and the enclosing controlled
        domain's coordinate width.

    Returns
    -------
    np.ndarray
        Three response columns: 8*x0, 2*x1, and x2-100.

    Notes
    -----
    Scale the first coordinate by eight, the second by two, and shift the third by 100. The
    first candidate therefore has raw quantities [2, 25, 25].

    Finite three-column samples give the first literal row measures [2,25,25].
    """
    return np.column_stack((8 * samples[:, 0], 2 * samples[:, 1], samples[:, 2] - 100))


class _SelectionDeficits:
    """Supply dimensionless deficits with an acceptance boundary at the box midpoint.

    Divide each signed distance from the midpoint by its half interval width.
    The first controlled design has three deficits of -0.5 and no physical constraints.
    """

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return normalized midpoint deficits and a zero-column physical feasibility array.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        DesignEvaluation
            Three dimensionless deficit columns and a zero-column physical feasibility
            array.

        Notes
        -----
        The midpoint [0.5,15,150] and half-widths [0.5,5,50] give the first controlled row
        deficits -0.5.
        """
        deficits = (samples - [0.5, 15, 150]) / [0.5, 5, 50]
        return DesignEvaluation(deficits, np.empty((len(samples), 0)))


def _selection_domain(*, normalized: bool = False) -> XRayDomain:
    """Build one later projection with three named quantities and deliberately different units.

    Parameters
    ----------
    normalized : bool, optional
        Whether the controlled domain returns normalized deficits instead of raw physical
        measures.

    Returns
    -------
    XRayDomain
        A three-variable XRayDomain retaining three quantities and only pair (1,2).

    Notes
    -----
    Raw functions produce physical measures. An evaluate method supplies normalized
    deficits. Both modes keep the same quantity metadata.

    Both modes share unit metadata so tests can detect physical units incorrectly attached
    to dimensionless deficits.
    """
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
    """A click on dimensions (1, 2) fills each field with its own coordinate and raw quantity.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The nearest literal row is [0.25, 12.5, 125]. Its three raw quantities are [2, 25, 25].
    The fields follow the order of the design variables, not the order of the clicked pair.

    Regression: selection displaying the wrong projection coordinates or raw quantities.
    """
    controller = create_xray_gui(
        _selection_domain(), show=False, render_policy=XRayRenderPolicy(render_dpi=40)
    )
    try:
        selected = controller.select_nearest((1, 2), 12.5, 125)
        assert selected is not None
        shown = [float(field.text()) for field in controller.window.selected_fields]
        np.testing.assert_allclose(shown, [0.25, 12.5, 125, 2, 25, 25], atol=1e-12)
        np.testing.assert_allclose(selected, [0.25, 12.5, 125], atol=1e-12)
        np.testing.assert_allclose(
            controller.runtime.selected_quantities["performance_measure"], [2, 25, 25], atol=1e-12
        )
    finally:
        controller.close()


def test_normalized_selection_shows_dimensionless_deficits_and_retains_all_columns() -> None:
    """Named normalized deficits omit physical units and keep all retained quantity columns.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each first-candidate coordinate lies one-quarter interval below the midpoint boundary.
    Dividing by the half interval width gives deficits -0.5. There is no raw measure
    metadata, so each quantity field must identify the dimensionless convention.

    Regression: normalized deficits being labeled with physical units or losing retained columns.
    """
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
    """Nearest selection exposes cached raw quantities and effective deficits.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Two zero raw measures under upper limits one normalize to deficits -1.

    Regression: selection reevaluating the model or losing cached raw measures and deficits.
    """
    domain = mixed_unit_domain()
    evaluated_rows: list[int] = []

    def observed_evaluator(samples: np.ndarray) -> np.ndarray:
        """Record actual model work before returning the controlled raw quantities.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        np.ndarray
            A len(samples)-by-two zero response matrix.

        Notes
        -----
        The captured count exposes unintended model work during nearest-sample selection.
        """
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


def test_returned_selection_and_observer_rows_have_independent_storage() -> None:
    """Returned-row writes and observer writes cannot alter retained design/quantity evidence.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Retained selection evidence owns its storage. Each returned row and observer delivery
    needs a separate mutable copy.

    Regression: caller or observer mutations rewriting retained selection evidence.
    """
    controller = create_xray_gui(
        parameter_domain(), show=False, render_policy=XRayRenderPolicy(render_dpi=40)
    )
    observed: list[np.ndarray] = []

    def edit_observer(row: np.ndarray) -> None:
        """Mutate this observer's row before the next observer receives its copy.

        Parameters
        ----------
        row : np.ndarray
            Mutable selected design vector delivered to one observer.

        Returns
        -------
        None
            No value is returned. The supplied mutable row is modified in place.

        Notes
        -----
        Each observer should receive its own copy, so this mutation must not reach other
        observers or retained evidence.
        """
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
    """Registered canvas callbacks select current rows and suppress stale observer delivery.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A parameter edit changes model inputs; refresh must replace both samples and selection
    state.

    Regression: stale canvas selection or old quantities surviving refresh.
    """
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
    """A moved solution-box or design-space bound keeps the shown samples selectable.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A bound decides only where samples are drawn, so each shown sample keeps the model values
    of its design. The projections become historical, but one sample stays exact. The axes keep
    their unit design space until the next draw. In units of the shown axis spans, the click at
    (0.3, 0.55) is nearer the sample at (0.25, 0.25). With the edited x length of 100, the y
    offset alone would decide, and the sample at (0.75, 0.75) would be nearer.

    Regression: a bound edit blocking selection until Update Plot, or selection measuring
    distance with the edited design space instead of the shown axes.
    """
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
    """A retained current sample set cannot deliver observers during background replacement.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    An update reserves the model and will replace projection evidence. Delivering selections
    during that interval would expose unstable state.

    Regression: observers receiving samples while background replacement is active.
    """
    started, release = Event(), Event()
    blocked = False

    def measure(samples: np.ndarray, parameters: np.ndarray) -> np.ndarray:
        """Hold the requested update until the test releases the unchanged numerical model.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.
        parameters : np.ndarray
            Shared nonempty real parameter vector; the first entry supplies the controlled
            raw response.

        Returns
        -------
        np.ndarray
            One raw response column equal to the first parameter for every sample.

        Notes
        -----
        Captured events control concurrency; an unreleased call raises after five seconds
        rather than hanging the suite.
        """
        if blocked:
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
