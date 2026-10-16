"""Check the exact-value editor: complete-row application, rejection, and model work.

Applying a row validates every field before it changes the domain. A rejected row restores the
retained valid text. Model-input edits start a projection job on a worker thread; display-only
edits, such as a color or a save destination, keep the current numeric evidence. The tests
apply the focused row with the Ctrl+Enter shortcut that the editor documents.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path
from threading import Event, get_ident

import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent
from numpy.testing import assert_allclose
from xray_domains import (
    constant_measure_domain,
)

from designopt.sso import (
    DesignEvaluation,
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
)
from designopt.xray import XRayController, XRayRenderPolicy, create_xray_gui


def _apply_focused_editor_row(controller: XRayController) -> None:
    """Press Ctrl+Enter in the editor window, which applies the row of the focused field."""
    assert controller.editor_figure is not None
    canvas = controller.editor_figure.canvas
    canvas.callbacks.process("key_press_event", KeyEvent("key_press_event", canvas, "ctrl+enter"))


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
        _apply_focused_editor_row(controller)
        np.testing.assert_allclose(
            controller.domain.design_space.as_array()[:, 0], [10, 20], atol=1e-12
        )
        np.testing.assert_allclose(
            controller.domain.solution_box.as_array()[:, 0], [12.00000001, 18], atol=1e-12
        )
        handle = controller.active_job
        assert handle is not None
        assert controller.job_service.wait(handle, 5)
        controller.poll_jobs()
        controller.editors["Design:0:box_upper"].set_val("nan")
        _apply_focused_editor_row(controller)
        np.testing.assert_allclose(
            float(controller.editors["Design:0:box_upper"].text), 18, atol=1e-12
        )
        assert controller.last_error is not None
    finally:
        controller.close()


class _NormalizedDeficits:
    """Return zero normalized deficits, so the evaluator itself defines acceptance."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return one satisfied deficit per design and no physical-feasibility channel."""
        return DesignEvaluation(np.zeros((len(samples), 1)), np.empty((len(samples), 0)))


def test_normalized_quantity_editor_applies_color_and_rejects_measure_limit_change() -> None:
    """Normalized deficits define acceptance; display-color proposals remain independent."""
    domain = XRayDomain(
        _NormalizedDeficits(),
        (DesignVariable("x", 0, 1, 0.2, 0.8), DesignVariable("y", 0, 1, 0.2, 0.8)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
    )
    controller = create_xray_gui(domain, show=False)
    try:
        controller.open_editor("QoI")
        controller.editors["QoI:0:color"].set_val("0, 1, 0")
        _apply_focused_editor_row(controller)
        assert controller.last_error is None
        assert_allclose(domain.quantities_of_interest[0].violation_color, [0, 1, 0], atol=1e-12)
        controller.editors["QoI:0:upper"].set_val("1")
        _apply_focused_editor_row(controller)
        assert isinstance(controller.last_error, ValueError)
        assert "measure limits" in str(controller.last_error)
        assert domain.quantities_of_interest[0].upper == pytest.approx(0.5)
    finally:
        controller.close()


def test_editor_apply_uses_worker_with_available_cancellation() -> None:
    """The actual Apply configured function commits inputs then executes a blocked model on a worker
    thread.
    """
    started, release, block = Event(), Event(), Event()
    threads = []
    domain = constant_measure_domain()

    def mapping(samples: np.ndarray) -> np.ndarray:
        """Expose controlled execution while supplying a known valid measure."""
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
        controller.open_editor("Output")
        controller.editors["Output:0:samples"].set_val("3")
        _apply_focused_editor_row(controller)
        assert started.wait(5)
        assert threads and all(identifier != get_ident() for identifier in threads)
        assert controller.active_job is not None
        assert controller.buttons["cancel"].active
        assert domain.number_samples_per_plot == 3
        assert controller.cancel_background_job()
    finally:
        release.set()
        controller.close()


def test_destination_only_editor_edit_preserves_current_evidence_without_model_work(
    tmp_path: Path,
) -> None:
    """Changing only the save destination neither submits a job nor invalidates projections."""
    calls = []
    domain = constant_measure_domain()

    def mapping(samples: np.ndarray) -> np.ndarray:
        """Record a model invocation without depending on internal call counts."""
        calls.append(True)
        return np.full((len(samples), 1), 0.25)

    domain.evaluator = mapping
    controller = create_xray_gui(domain, show=False)
    try:
        calls.clear()
        samples = controller.runtime.projections[0].samples.copy()
        controller.open_editor("Output")
        controller.editors["Output:0:directory"].set_val(str(tmp_path))
        _apply_focused_editor_row(controller)
        assert not calls
        assert controller.active_job is None
        assert controller.ready
        assert controller.runtime.save_directory == tmp_path
        np.testing.assert_allclose(controller.runtime.projections[0].samples, samples, atol=1e-12)
    finally:
        controller.close()


def test_headless_editor_and_cleanup_remain_controller_owned() -> None:
    """Opening and closing an editor without a display preserves reusable engine exports."""
    controller = create_xray_gui(constant_measure_domain(), show=False)
    try:
        controller.open_editor("QoI")
        controller.open_editor("Output")
        assert controller.editor_figure is not None
        assert controller.runtime.session_record()["projection_status"] == "current"
    finally:
        controller.close()
    assert controller.editor_figure is None
    assert not controller.view.controls
    assert not controller.view.axes
    assert controller.runtime.projections
