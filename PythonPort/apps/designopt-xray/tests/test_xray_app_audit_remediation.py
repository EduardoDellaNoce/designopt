"""Check current sample selection, public record edits, and independent editor/export policies.

Use literal two-row designs and raw measures. Exercise canvas events without opening a window.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import re
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent, MouseEvent

from designopt.sso.models import Box, DesignEvaluation
from designopt.sso.xray import DesignParameter, DesignVariable, QuantityOfInterest, XRayDomain
from designopt.xray import XRayRenderPolicy, create_xray_gui
from designopt.xray._editor import _design_editor_record, _qoi_editor_record
from designopt.xray._export import _staged_export


def _samples(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
    """Return two literal unit-box rows for selection, independent of random draws."""
    return np.array([[0.25, 0.25], [0.75, 0.75]])


def _measure(samples: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Return the shared parameter as one raw quantity per sample."""
    return np.full((len(samples), 1), parameters[0])


def _domain() -> XRayDomain:
    """Build a two-row projection whose raw quantity changes after a parameter edit."""
    return XRayDomain(
        _measure,
        (DesignVariable("x", 0, 1, 0, 1), DesignVariable("y", 0, 1, 0, 1)),
        (QuantityOfInterest("q", upper=0.5),),
        (DesignParameter("p", 0.25),),
        number_samples_per_plot=2,
        sampling_method=_samples,
    )


def _selection_samples(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
    """Return two literal designs inside the three-variable selection box.

    Different coordinate scales expose confusion between full-design order and projection order.
    The supplied random generator remains unused because these tests control the candidate rows.
    """
    return np.array([[0.25, 12.5, 125.0], [0.75, 17.5, 175.0]])


def _selection_measures(samples: np.ndarray) -> np.ndarray:
    """Return three raw quantities with manually calculable values for each controlled design.

    Scale the first coordinate by eight, the second by two, and shift the third by 100.
    The first candidate therefore has raw quantities [2, 25, 25].
    """
    return np.column_stack((8 * samples[:, 0], 2 * samples[:, 1], samples[:, 2] - 100))


class _SelectionDeficits:
    """Supply dimensionless deficits with an acceptance boundary at the box midpoint.

    Divide each signed distance from the midpoint by its half interval width.
    The first controlled design has three deficits of -0.5 and no physical constraints.
    """

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return normalized midpoint deficits and a zero-column physical-feasibility array."""
        deficits = (samples - [0.5, 15, 150]) / [0.5, 5, 50]
        return DesignEvaluation(deficits, np.empty((len(samples), 0)))


def _selection_domain(*, normalized: bool = False) -> XRayDomain:
    """Build one later projection with three named quantities and deliberately different units.

    Raw functions produce physical measures. An evaluate method supplies normalized deficits.
    Keep the same quantity metadata in both modes to detect physical-unit labels on deficits.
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

    Allow ordinary or scientific notation and optional unit metadata between the label and value.
    Tests compare numerical meaning without requiring one complete display-format string.
    """
    match = re.search(rf"\b{re.escape(name)}\b[^=]*=\s*([-+0-9.eE]+)", text)
    assert match is not None, f"missing displayed selection value for {name}"
    return float(match.group(1))


def test_later_projection_selection_shows_clicked_coordinates_and_named_raw_units() -> None:
    """A click on dimensions (1, 2) shows their coordinates and physical quantity units.

    The nearest literal row is [0.25, 12.5, 125]. Its three raw quantities are [2, 25, 25].
    The status shows two coordinates and two quantities, while the session retains all columns.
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

    Each first-candidate coordinate lies one-quarter interval below the midpoint boundary.
    Dividing by the half interval width gives deficits -0.5.
    There is no raw measure metadata, so the status must identify the dimensionless convention.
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


def test_returned_selection_and_observer_rows_have_independent_storage() -> None:
    """Returned-row writes and observer writes cannot alter retained design/quantity evidence."""
    controller = create_xray_gui(
        _domain(), show=False, render_policy=XRayRenderPolicy(render_dpi=40)
    )
    observed: list[np.ndarray] = []

    def edit_observer(row: np.ndarray) -> None:
        """Mutate this observer's row before the next observer receives its copy."""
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
    """Registered canvas callbacks select current rows and suppress stale observer delivery."""
    controller = create_xray_gui(
        _domain(), show=False, render_policy=XRayRenderPolicy(render_dpi=40)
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
        controller.domain.update_design_parameters(0.75, 0)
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
    """A retained current sample set cannot deliver observers during background replacement."""
    started, release = Event(), Event()
    blocked = False

    def measure(samples: np.ndarray, parameters: np.ndarray) -> np.ndarray:
        """Hold the requested update until the test releases the unchanged numerical model."""
        if blocked:
            started.set()
            if not release.wait(5):
                raise TimeoutError("controlled_model_release")
        return _measure(samples, parameters)

    domain = _domain()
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
        _domain(), show=False, render_policy=XRayRenderPolicy(render_dpi=40)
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


def test_design_editor_constructs_disjoint_complete_geometry_without_mutating_record() -> None:
    """Complete-row construction accepts valid disjoint intervals without intermediate changes."""
    current = DesignVariable("x", 0, 1, 0.2, 0.8)
    proposed = _design_editor_record(
        current, {"space_lower": "10", "space_upper": "20", "box_lower": "12", "box_upper": "18"}
    )
    np.testing.assert_allclose(
        [proposed.lower, proposed.upper, proposed.box_lower, proposed.box_upper],
        [10, 20, 12, 18],
        atol=1e-12,
    )
    with pytest.raises(ValueError):
        _design_editor_record(
            current,
            {"space_lower": "10", "space_upper": "20", "box_lower": "12", "box_upper": "nan"},
        )
    np.testing.assert_allclose(
        [current.lower, current.upper, current.box_lower, current.box_upper],
        [0, 1, 0.2, 0.8],
        atol=1e-12,
    )


def test_normalized_quantity_editor_allows_color_and_rejects_measure_limit_change() -> None:
    """Normalized deficits define acceptance; display-color proposals can remain independent."""
    current = QuantityOfInterest("q", upper=0.5)
    proposed = _qoi_editor_record(
        current, {"lower": "-inf", "upper": "0.5", "color": "0, 1, 0"}, normalized=True
    )
    np.testing.assert_allclose(proposed.violation_color, [0, 1, 0], atol=1e-12)
    with pytest.raises(ValueError, match="measure limits"):
        _qoi_editor_record(
            current, {"lower": "-inf", "upper": "1", "color": "0, 1, 0"}, normalized=True
        )
    assert current.upper == pytest.approx(0.5)


def test_staged_export_commits_complete_files_and_rejects_existing_destination(
    tmp_path: Path,
) -> None:
    """Successful writers commit their bytes and cannot overwrite a prior complete folder."""
    destination = tmp_path / "result"
    with _staged_export(destination, maximum_bytes=10) as staging:
        (staging / "data.bin").write_bytes(b"sample")
        assert not destination.exists()
    assert (destination / "data.bin").read_bytes() == b"sample"
    assert not staging.exists()
    with pytest.raises(FileExistsError), _staged_export(destination, maximum_bytes=10):
        raise AssertionError("existing export was writable")
    assert (destination / "data.bin").read_bytes() == b"sample"


@pytest.mark.parametrize("failure", ["writer", "byte_limit"])
def test_staged_export_removes_incomplete_files_on_failure(tmp_path: Path, failure: str) -> None:
    """Writer failure and excessive output remove staging without disturbing neighboring files."""
    sentinel = tmp_path / "keep.bin"
    sentinel.write_bytes(b"keep")
    destination = tmp_path / "result"
    with (
        pytest.raises((RuntimeError, ValueError)),
        _staged_export(destination, maximum_bytes=2) as staging,
    ):
        (staging / "data.bin").write_bytes(b"sample")
        if failure == "writer":
            raise RuntimeError("controlled_writer_failure")
    assert not staging.exists()
    assert not destination.exists()
    assert sentinel.read_bytes() == b"keep"
