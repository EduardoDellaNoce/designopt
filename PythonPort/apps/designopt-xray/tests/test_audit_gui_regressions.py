"""Check X-Ray window closure, asynchronous startup, and requirement controls.

Use controlled model functions and input events to verify visible controller behavior.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from threading import Event, get_ident

import numpy as np
import pytest
from matplotlib.backend_bases import CloseEvent
from matplotlib.colors import to_rgba

from designopt.sso import DesignVariable, QuantityOfInterest, XRayDomain
from designopt.xray import create_xray_gui


def _domain() -> XRayDomain:
    """Create a small raw-measure domain for graphical user interface (GUI) control tests."""
    return XRayDomain(
        lambda x: np.zeros((len(x), 1)),
        (DesignVariable("x", 0, 1, 0.25, 0.75), DesignVariable("y", 0, 1, 0.25, 0.75)),
        (QuantityOfInterest("q", upper=1.0),),
        number_samples_per_plot=2,
    )


def test_native_close_shuts_down_the_job_service() -> None:
    """The window-manager close event rejects all subsequent jobs."""
    controller = create_xray_gui(_domain(), show=False)
    try:
        canvas = controller.figure.canvas
        canvas.callbacks.process("close_event", CloseEvent("close_event", canvas))
        with pytest.raises(RuntimeError, match="shut down"):
            controller.job_service.submit_projection_evaluation(controller.runtime)
    finally:
        controller.close()


def test_async_startup_uses_worker_and_exposes_cancel() -> None:
    """A blocked first model call leaves an available window and cancel action."""
    started, release = Event(), Event()
    evaluator_thread: list[int] = []
    domain = _domain()

    def evaluate(samples: np.ndarray) -> np.ndarray:
        """Wait for controlled release while recording the executing thread."""
        evaluator_thread.append(get_ident())
        started.set()
        if not release.wait(5):
            raise RuntimeError("test evaluator was not released")
        return np.zeros((len(samples), 1))

    domain.evaluator = evaluate
    controller = create_xray_gui(domain, show=False, synchronous_initial=False)
    try:
        assert started.wait(5)
        assert all(identifier != get_ident() for identifier in evaluator_thread)
        assert controller.buttons["cancel"].active
        assert controller.cancel_background_job()
    finally:
        release.set()
        controller.close()


def test_duplicate_qoi_labels_toggle_the_clicked_requirement() -> None:
    """Checkbox positions remain aligned when display labels are identical."""
    domain = _domain()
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


def test_color_and_label_options_reach_rendered_artists() -> None:
    """Color aliases and label formatting are applied through the public factory."""
    domain = _domain()
    domain.configure(plot_options_good={"Color": "red"}, axis_labels_options={"FontSize": 28})
    controller = create_xray_gui(domain, show=False)
    try:
        axis = next(iter(controller.axes.values()))
        assert axis.xaxis.label.get_fontsize() == pytest.approx(28)
        assert axis.yaxis.label.get_fontsize() == pytest.approx(28)
        assert any(
            np.allclose(color, to_rgba("red"), atol=1e-12)
            for collection in axis.collections
            for color in collection.get_facecolors()
        )
    finally:
        controller.close()


def test_paired_limit_failure_preserves_prior_interval() -> None:
    """An invalid upper limit cannot commit a new lower limit."""
    domain = _domain()
    before = domain.get_quantities_of_interest_limits()
    controller = create_xray_gui(domain, show=False)
    try:
        with pytest.raises(ValueError):
            controller.set_qoi_limits(0, -2, np.nan)
        np.testing.assert_allclose(domain.get_quantities_of_interest_limits(), before, atol=1e-12)
    finally:
        controller.close()


def test_nested_option_data_is_isolated_from_caller_mutation() -> None:
    """Domain configuration copies nested changeable sampler options to isolate caller changes."""
    domain = _domain()
    offsets = [0.4, 0.6]
    domain.configure(sampling_options={"offsets": offsets})
    offsets[:] = [5.0, 6.0]

    def sampler(
        box: object, count: int, rng: np.random.Generator, *, offsets: tuple[float, ...]
    ) -> np.ndarray:
        """Use captured configured coordinates to draw in-domain proposals."""
        return np.tile(offsets, (count, 1))

    domain.configure(sampling_method=sampler)
    controller = create_xray_gui(domain, show=False)
    try:
        np.testing.assert_allclose(
            controller.runtime.projections[0].samples, [[0.4, 0.6], [0.4, 0.6]], atol=1e-12
        )
    finally:
        controller.close()
