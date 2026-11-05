# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check desktop readiness and background results against declared model inputs.

The tests use offset models to distinguish coefficient edits from runtime counters. Domain
revision remains unchanged when the model itself receives the edit.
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
        """Initialize an admissible response and empty runtime evidence.

        No inputs.

        Returns
        -------
        None
            No value is returned. The instance stores offset=-1.0 and rows=0.

        Notes
        -----
        Only offset changes the physical result; rows records work without changing the
        declared computation.
        """
        self.offset = -1.0
        self.rows = 0

    def configuration_snapshot(self) -> tuple[Mapping[str, float], bool]:
        """Declare the result-affecting offset for this exact model.

        No inputs.

        Returns
        -------
        tuple[Mapping[str, float], bool]
            A mapping containing offset and a completeness flag true only for this exact
            class.

        Notes
        -----
        Subclasses can add undeclared model inputs, so they cannot inherit a complete
        declaration automatically.
        """
        return {"offset": self.offset}, type(self) is _DeclaredModel

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Count queried rows and return one fixed deficit per design.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        DesignEvaluation
            One performance column equal to offset and zero physical feasibility columns.

        Notes
        -----
        The row counter changes runtime evidence but has no role in the returned numeric
        response.
        """
        self.rows += len(samples)
        return DesignEvaluation(
            np.full((len(samples), 1), self.offset), np.empty((len(samples), 0))
        )


def _domain(model: _DeclaredModel) -> XRayDomain:
    """Configure a two-row projection over a two-variable unit box.

    Parameters
    ----------
    model : _DeclaredModel
        Declared fixed-offset model whose configuration snapshot distinguishes coefficients
        from runtime counters.

    Returns
    -------
    XRayDomain
        A two-variable XRayDomain with solution bounds [0,1], upper quantity limit one, and
        two samples.

    Notes
    -----
    The supplied model returns normalized deficits, so its declared offset determines
    acceptance directly.
    """
    return XRayDomain(
        model,
        (DesignVariable("x", 0, 1, 0, 1), DesignVariable("y", 0, 1, 0, 1)),
        (QuantityOfInterest("q", upper=1),),
        number_samples_per_plot=2,
    )


def test_readiness_accepts_counter_updates_and_detects_model_offset_edits() -> None:
    """A coefficient edit invalidates displayed evidence even without a domain assignment.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Only the declared offset affects outputs; the row counter records work without changing
    the model.

    Regression: runtime counters making results stale or coefficient edits leaving them current.
    """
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
    """Completed worker evidence cannot be committed against changed model inputs.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The completed proposal records its model configuration. Changing the declared offset
    makes that evidence stale before commitment.

    Regression: completed worker evidence committing against modified model coefficients.
    """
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
    """Earlier window controls cannot change the replacement session's accepted bounds.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Keep a prior slider and use it after replacement. Session ownership closes the earlier
    controller and rejects its retained control callbacks.

    Regression: retired controls editing replacement or independent session state.
    """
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
    """A requirement color changes rendering metadata without making samples stale.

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
    Export retained numerical evidence after a color edit. Color is absent from the
    computation declaration because it does not change model deficits.

    Regression: color edits invalidating data or active-limit edits retaining stale data.
    """
    controller = create_xray_gui(_domain(_DeclaredModel()), show=False)
    try:
        domain = controller.domain
        domain.set_quantities_of_interest(
            [replace(domain.quantities_of_interest[0], violation_color=(0, 1, 0))]
        )
        assert controller.ready
        with np.load(controller.runtime.export_npz(tmp_path / "colors.npz")) as archive:
            np.testing.assert_allclose(
                archive["projection_0_performance_deficit"], [[-1], [-1]], atol=1e-12
            )
        domain.set_quantities_of_interest([replace(domain.quantities_of_interest[0], active=False)])
        assert not controller.ready
    finally:
        controller.close()
