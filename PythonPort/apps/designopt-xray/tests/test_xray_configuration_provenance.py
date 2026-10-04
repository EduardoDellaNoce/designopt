"""Check desktop readiness and background results against declared model inputs.

Use offset models to distinguish coefficient edits from runtime counters. Domain
revision remains unchanged when the model itself receives the edit.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest

from designopt.sso import DesignEvaluation
from designopt.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain, XRaySession
from designopt.xray import create_xray_gui
from designopt.xray._jobs import XRayJobCompleted, XRayJobService


class _DeclaredModel:
    """Declare an offset and exclude the row counter from model inputs."""

    def __init__(self) -> None:
        """Initialize an admissible response and empty runtime evidence."""
        self.offset = -1.0
        self.rows = 0

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        """Declare the result-affecting offset for this exact model."""
        return {"offset": self.offset}, type(self) is _DeclaredModel

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Count queried rows and return one fixed deficit per design."""
        self.rows += len(samples)
        return DesignEvaluation(
            np.full((len(samples), 1), self.offset), np.empty((len(samples), 0))
        )


def _domain(model: object) -> XRayDomain:
    """Configure a two-row projection over a two-variable unit box."""
    return XRayDomain(
        model,
        (DesignVariable("x", 0, 1, 0, 1), DesignVariable("y", 0, 1, 0, 1)),
        (QuantityOfInterest("q", upper=1),),
        number_samples_per_plot=2,
    )


def test_readiness_accepts_counter_updates_and_detects_model_offset_edits() -> None:
    """A coefficient edit invalidates displayed evidence even without a domain assignment."""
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
    """Completed worker evidence cannot be committed against changed model inputs."""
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
