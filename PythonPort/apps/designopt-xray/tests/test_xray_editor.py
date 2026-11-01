# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the exact-value editor: complete-row application, rejection, and model work.

Applying a row validates every field before it changes the domain. A rejected row restores the
retained valid text. Input edits leave projections historical until Update plot; display-only
edits, such as a color or a save destination, keep the current numeric evidence. The tests
apply the focused row with the Ctrl+Enter shortcut that the editor documents.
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

from designopt.core import DesignEvaluation
from designopt.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain
from designopt.xray import XRayController, XRayRenderPolicy, create_xray_gui


def _apply_focused_editor_row(controller: XRayController) -> None:
    """Press Ctrl+Enter in the editor window, which applies the row of the focused field.

    Parameters
    ----------
    controller : XRayController
        Live controller owned by the enclosing test; its owner thread performs the requested
        interaction.

    Returns
    -------
    None
        No value is returned. Registered editor callbacks process the key event.

    Notes
    -----
    The editor must already exist; keyboard dispatch exercises the public documented apply
    action.
    """
    assert controller.editor_figure is not None
    canvas = controller.editor_figure.canvas
    canvas.callbacks.process("key_press_event", KeyEvent("key_press_event", canvas, "ctrl+enter"))


def test_exact_editor_accepts_disjoint_bounds_atomically_and_restores_rejection() -> None:
    """Complete row edits accept a new geometry and rejected text resets visibly.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Use two variables and render at 72 dots per inch (DPI). Row validation and worker
    completion do not depend on additional projection panels or pixel resolution.

    Regression: editor fields applying separately or retaining invalid text after rejection.
    """

    def zero_measures(samples: np.ndarray) -> np.ndarray:
        """Return two satisfied raw response columns for the controlled editor domain.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        np.ndarray
            A floating response matrix with shape (len(samples),2), filled with zero.

        Notes
        -----
        Constant measures isolate complete-row bound validation from physical-model
        variation.
        """
        return np.zeros((len(samples), 2))

    domain = XRayDomain(
        zero_measures,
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
        assert controller.active_job is None
        assert not controller.runtime.is_current("projection")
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


def test_normalized_quantity_editor_applies_color_and_rejects_measure_limit_change() -> None:
    """Normalized deficits define acceptance; display-color proposals remain independent.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The evaluator already defines normalized acceptance. Colors affect display only, while
    raw measure limits cannot redefine those deficits.

    Regression: normalized editors changing measure limits or rejecting color edits.
    """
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


def test_editor_apply_waits_for_update_before_worker_evaluation() -> None:
    """Apply changes inputs without evaluation; Update plot starts cancellable worker work.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The blocking callback identifies the worker thread only after Update plot.

    Regression: editor Apply evaluating before Update plot or that update disabling cancellation.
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
        controller.open_editor("Output")
        controller.editors["Output:0:samples"].set_val("3")
        _apply_focused_editor_row(controller)
        assert not started.is_set()
        assert controller.active_job is None
        assert not controller.runtime.is_current("projection")
        assert domain.number_samples_per_plot == 3
        canvas = controller.figure.canvas
        canvas.callbacks.process("key_press_event", KeyEvent("key_press_event", canvas, "u"))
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
    """Changing only the save destination neither submits a job nor invalidates projections.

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
    The destination changes where evidence is saved. It changes no sampled design,
    parameter, or requirement input.

    Regression: save-directory edits triggering evaluations or invalidating current projections.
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
        The call list detects any evaluation caused by a destination-only edit without
        depending on startup call counts.
        """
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
    """Opening and closing an editor without a display preserves reusable engine exports.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The controller owns editor figures and widgets. The engine session owns retained
    projection evidence independently of the window lifecycle.

    Regression: headless editor cleanup retaining controls or destroying reusable engine evidence.
    """
    controller = create_xray_gui(constant_measure_domain(), show=False)
    try:
        controller.open_editor("QoI")
        controller.open_editor("Output")
        assert controller.editor_figure is not None
        assert controller.runtime.session_record()["projection_status"] == "current"
    finally:
        controller.close()
    assert controller.editor_figure is None
    assert not controller.axes
    assert not controller.buttons
    assert controller.runtime.projections
