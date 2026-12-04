# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that readiness and background results follow declared model inputs.
Runtime counters on the model do not count as inputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from designoptpy.core import DesignEvaluation
from designoptpy.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain, XRaySession
from designoptpy.xray import create_xray_gui
from designoptpy.xray._jobs import XRayJobCompleted, XRayJobService


class _DeclaredModel:
    """Declare an offset and exclude the row counter from model inputs."""

    def __init__(self) -> None:
        """Start with the offset -1.0 and a zero row counter."""
        self.offset = -1.0
        self.rows = 0

    def configuration_snapshot(self) -> tuple[Mapping[str, float], bool]:
        """Declare the offset as the only model input."""
        # A subclass can add undeclared inputs, so it does not inherit a complete declaration.
        return {"offset": self.offset}, type(self) is _DeclaredModel

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Count the queried rows and return the offset as each deficit."""
        self.rows += len(samples)
        return DesignEvaluation(
            np.full((len(samples), 1), self.offset), np.empty((len(samples), 0))
        )


def _domain(model: _DeclaredModel) -> XRayDomain:
    """Create a two-variable unit-box domain with two samples per projection."""
    return XRayDomain(
        model,
        (DesignVariable("x", 0, 1, 0, 1), DesignVariable("y", 0, 1, 0, 1)),
        (QuantityOfInterest("q", upper=1),),
        number_samples_per_plot=2,
    )


def test_readiness_accepts_counter_updates_and_detects_model_offset_edits() -> None:
    """A declared offset edit makes results stale; a runtime counter change does not."""
    model = _DeclaredModel()
    controller = create_xray_gui(_domain(model), show=False)
    try:
        assert model.rows > 0
        assert controller.ready
        model.offset = 2
        assert not controller.ready
        assert controller.runtime.result_configuration_status()["inputs_changed"]
    finally:
        controller.close()


def test_background_result_rejects_a_subsequent_declared_model_edit() -> None:
    """A worker result is rejected as stale after a declared model input edit."""
    model = _DeclaredModel()
    session = XRaySession(_domain(model))
    service = XRayJobService()
    try:
        handle = service.submit_projection_evaluation(session, rng=np.random.default_rng(7))
        assert service.wait(handle, 5)
        completed = [
            event for event in service.poll_events() if isinstance(event, XRayJobCompleted)
        ]
        assert completed
        model.offset = 3
        with pytest.raises(ValueError, match="stale"):
            session.commit_result(completed[0].result)
        assert not session.projections
    finally:
        service.shutdown()


def test_shared_session_replacement_retires_prior_controls() -> None:
    """A replaced controller's controls cannot edit the shared session's bounds."""
    domain = _domain(_DeclaredModel())
    session = XRaySession(domain)
    previous = create_xray_gui(domain, session, show=False)
    independent = create_xray_gui(_domain(_DeclaredModel()), show=False)
    replacement = None
    try:
        replacement = create_xray_gui(domain, session, show=False)
        assert not previous.ready
        with pytest.raises(RuntimeError, match="figure"):
            _ = previous.figure
        with pytest.raises(RuntimeError, match="window"):
            _ = previous.window
        previous._on_box_interval_edited(0, 0.25, 0.75)
        np.testing.assert_allclose(domain.solution_box.as_array()[:, 0], [0, 1], atol=1e-12)
        assert replacement.ready
        assert independent.ready
        replacement.window.sliders[0].values_changed.emit(0.1, 0.9)
        np.testing.assert_allclose(domain.solution_box.as_array()[:, 0], [0.1, 0.9], atol=1e-12)
    finally:
        previous.close()
        independent.close()
        if replacement is not None:
            replacement.close()


def test_color_edit_keeps_controller_ready_and_numeric_export_current(tmp_path: Path) -> None:
    """A color edit keeps the samples current; deactivating a requirement does not."""
    controller = create_xray_gui(_domain(_DeclaredModel()), show=False)
    try:
        domain = controller.domain
        domain.set_quantities_of_interest(
            [replace(domain.quantities_of_interest[0], violation_color=(0, 1, 0))]
        )
        # Color does not change the model deficits, so it is not a declared input.
        assert controller.ready
        with np.load(controller.runtime.export_npz(tmp_path / "colors.npz")) as archive:
            np.testing.assert_allclose(
                archive["projection_0_performance_deficit"], [[-1], [-1]], atol=1e-12
            )
        domain.set_quantities_of_interest([replace(domain.quantities_of_interest[0], active=False)])
        assert not controller.ready
    finally:
        controller.close()
