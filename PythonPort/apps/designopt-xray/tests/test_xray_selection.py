"""Check nearest-sample selection, its displayed quantities, and its independent storage.

A click selects the nearest current sample in normalized coordinates. The status text shows
the clicked projection coordinates and their quantities with physical units, or dimensionless
deficits for normalized evaluators. Selection never evaluates the model again, and it is
suppressed while the displayed samples are stale or being replaced.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import re
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent, MouseEvent
from xray_domains import (
    mixed_unit_domain,
    parameter_domain,
    parameter_measure,
)

from designopt.core import DesignEvaluation
from designopt.core.geometry import Box
from designopt.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain
from designopt.xray import XRayRenderPolicy, create_xray_gui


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
    Return None. The test protects the separate physical classification and prevents a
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
        displayed = " ".join(artist.get_text() for artist in controller.figure.texts)
        expected_response = "rejected" if rejected else "available"
        assert f"Model response: {expected_response}" in displayed
        assert f"Physical feasibility: {expected_physical}" in displayed
        controller.refresh()
        assert controller.runtime.selected_values is None
        assert not controller.runtime.selected_quantities
        displayed = " ".join(artist.get_text() for artist in controller.figure.texts)
        assert "Model response:" not in displayed
        assert "Physical feasibility:" not in displayed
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
    deficits. Keep the same quantity metadata in both modes to detect physical-unit labels
    on deficits.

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


def _displayed_selection_value(text: str, name: str) -> float:
    """Read the numerical value associated with a named field in rendered selection text.

    Parameters
    ----------
    text : str
        Rendered selection status containing the requested named numeric field.
    name : str
        Displayed field label whose numeric value is required, such as Chord or Mass.

    Returns
    -------
    float
        The parsed finite-format decimal or scientific-notation value for name.

    Notes
    -----
    Allow ordinary or scientific notation and optional unit metadata between the label and
    value. Tests compare numerical meaning without requiring one complete display-format
    string.

    The regular expression allows intervening unit metadata and rejects an absent field with
    an assertion.
    """
    match = re.search(rf"\b{re.escape(name)}\b[^=]*=\s*([-+0-9.eE]+)", text)
    assert match is not None, f"missing displayed selection value for {name}"
    return float(match.group(1))


def test_later_projection_selection_shows_clicked_coordinates_and_named_raw_units() -> None:
    """A click on dimensions (1, 2) shows their coordinates and physical quantity units.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The nearest literal row is [0.25, 12.5, 125]. Its three raw quantities are [2, 25, 25].
    The status shows two coordinates and two quantities, while the session retains all
    columns.

    Regression: selection displaying the wrong projection coordinates or raw units.
    """
    controller = create_xray_gui(
        _selection_domain(), show=False, render_policy=XRayRenderPolicy(render_dpi=40)
    )
    try:
        selected = controller.select_nearest((1, 2), 12.5, 125)
        assert selected is not None
        displayed = " ".join(artist.get_text() for artist in controller.figure.texts)
        assert displayed.index("Chord") < displayed.index("Height") < displayed.index("Mass")
        assert "Width" not in displayed
        assert "Reserve" not in displayed
        assert "cm" in displayed and "mm" in displayed
        assert "kg" in displayed and "K" in displayed
        np.testing.assert_allclose(
            [_displayed_selection_value(displayed, name) for name in ("Chord", "Height")],
            [12.5, 125],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            [_displayed_selection_value(displayed, name) for name in ("Mass", "Temperature")],
            [2, 25],
            atol=1e-12,
        )
        assert re.search(r"\b1\s+quantit", displayed)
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
    metadata, so the status must identify the dimensionless convention.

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
        displayed = " ".join(artist.get_text() for artist in controller.figure.texts)
        assert "dimensionless" in displayed and "deficit" in displayed
        assert "kg" not in displayed and "K" not in displayed
        assert "Mass" in displayed and "Temperature" in displayed
        np.testing.assert_allclose(
            [_displayed_selection_value(displayed, name) for name in ("Mass", "Temperature")],
            [-0.5, -0.5],
            atol=1e-12,
        )
        assert re.search(r"\b1\s+quantit", displayed)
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
        event = KeyEvent("key_press_event", controller.figure.canvas, key="u")
        controller.figure.canvas.callbacks.process("key_press_event", event)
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
