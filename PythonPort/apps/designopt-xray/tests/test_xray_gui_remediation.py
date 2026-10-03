"""Check X-Ray editing, retained evidence, and rendering resource limits.

Use controlled worker functions and exact editor inputs to verify domain updates and failure
recovery.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path
from threading import Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backend_bases import Event as CanvasEvent

from designopt.sso import (
    BoxSsoOptions,
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRayResourceLimits,
)
from designopt.xray import XRayController, XRayRenderPolicy, create_xray_gui


def _domain() -> XRayDomain:
    """Create a compact domain with bounded unit geometry and two samples."""
    return XRayDomain(
        lambda samples: np.full((len(samples), 1), 0.25),
        (DesignVariable("x", 0, 1, 0.2, 0.8), DesignVariable("y", 0, 1, 0.2, 0.8)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
    )


def _finish(controller: XRayController) -> None:
    """Wait for controlled worker jobs that have not timed out and apply each result on the
    controller thread.
    """
    for _ in range(3):
        handle = controller.active_job
        if handle is None:
            return
        assert controller.job_service.wait(handle, 5)
        controller.poll_jobs()
    assert controller.active_job is None


def test_editor_apply_uses_worker_with_available_cancellation() -> None:
    """The actual Apply configured function commits inputs then executes a blocked model on a worker
    thread.
    """
    started, release, block = Event(), Event(), Event()
    threads = []
    domain = _domain()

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
        controller._apply_editor_event(
            0, CanvasEvent("button_press_event", controller.editor_figure.canvas)
        )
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
    domain = _domain()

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
        controller._apply_editor_event(
            0, CanvasEvent("button_press_event", controller.editor_figure.canvas)
        )
        assert not calls
        assert controller.active_job is None
        assert controller.ready
        assert controller.runtime.save_directory == tmp_path
        np.testing.assert_allclose(controller.runtime.projections[0].samples, samples, atol=1e-12)
    finally:
        controller.close()


def test_gui_discard_recovers_combined_save_and_preserves_manual_geometry(tmp_path: Path) -> None:
    """Optimize, edit, refresh and discard allow a current archive through graphical user interface
    (GUI) actions.
    """
    domain = _domain()
    domain.configure(optimization_options=BoxSsoOptions(maximum_iterations=1, number_samples=2))
    controller = create_xray_gui(domain, show=False)
    try:
        controller._on_optimize(SimpleNamespace())
        _finish(controller)
        assert controller.runtime.optimization is not None
        controller.open_editor("Design")
        controller.editors["Design:0:box_lower"].set_val("0.3")
        controller.editors["Design:0:box_upper"].set_val("0.7")
        controller._apply_editor_event(
            0, CanvasEvent("button_press_event", controller.editor_figure.canvas)
        )
        _finish(controller)
        assert controller.ready
        assert controller.save_safely(tmp_path) is None
        assert isinstance(controller.last_error, ValueError)
        samples = controller.runtime.projections[0].samples.copy()
        controller.discard_optimization()
        assert controller.ready
        folder = controller.save_safely(tmp_path)
        assert folder is not None
        with np.load(folder / "data.npz", allow_pickle=False) as archive:
            assert "optimization_candidate_box" not in archive
            np.testing.assert_allclose(archive["solution_box"][:, 0], [0.3, 0.7], atol=1e-12)
            np.testing.assert_allclose(archive["projection_0_samples"], samples, atol=1e-12)
    finally:
        controller.close()


def test_frontend_admission_rejects_canvas_larger_than_domain_memory_limit() -> None:
    """A small engine plan does not authorize a much larger red, green, blue, and alpha (RGBA)
    canvas.
    """
    domain = _domain()
    domain.resource_limits = XRayResourceLimits(maximum_memory_estimate_bytes=16_384)
    with pytest.raises(ValueError, match="renderer raster"):
        create_xray_gui(domain, show=False)


def test_frontend_policy_admits_controlled_canvas_and_rejects_export_before_creation(
    tmp_path: Path,
) -> None:
    """Separate current/export dots-per-inch (DPI) estimates are enforced before raster export."""
    policy = XRayRenderPolicy(render_dpi=40, export_dpi=300, maximum_raster_bytes=2_000_000)
    controller = create_xray_gui(_domain(), show=False, render_policy=policy)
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


def test_headless_editor_and_cleanup_remain_controller_owned() -> None:
    """Opening and closing an editor without a display preserves reusable engine exports."""
    controller = create_xray_gui(_domain(), show=False)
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
