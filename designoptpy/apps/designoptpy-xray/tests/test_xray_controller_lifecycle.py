# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check X-Ray controller creation, retained failures, startup choices, and closure."""

from __future__ import annotations

from threading import Event, Lock, get_ident

import numpy as np
import pytest
from xray_domains import (
    RadialDeficits,
    metadata_variables,
    zero_measure_domain,
)

from designoptpy.core import DesignEvaluation
from designoptpy.sso import BoxSsoOptions, LeannessPolicy
from designoptpy.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain, XRaySession
from designoptpy.xray import create_xray_gui


class _SwitchableEvaluator(RadialDeficits):
    """Return radial deficits, or raise one retained error while fail is set."""

    def __init__(self, *, fail: bool = False) -> None:
        """Set the initial failure state and create the retained error."""
        self.fail = fail
        # Tests compare identity, so a replacement wrapper error does not pass.
        self.error = RuntimeError("model unavailable")

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Raise the retained error when fail is set; else return radial deficits."""
        if self.fail:
            raise self.error
        return super().evaluate(samples)


class _CountingDeficits(RadialDeficits):
    """Return radial deficits and record the number of rows of each model call."""

    def __init__(self) -> None:
        """Start with an empty call record."""
        self.rows: list[int] = []

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Record the row count and return the radial deficits."""
        self.rows.append(len(samples))
        return super().evaluate(samples)


def test_controller_requires_a_domain() -> None:
    """The factory rejects an input that is not an XRayDomain."""
    with pytest.raises(TypeError, match="XRayDomain"):
        create_xray_gui(object(), show=False)  # type: ignore[arg-type]


def test_controller_requires_at_least_one_design_variable() -> None:
    """The factory rejects a domain without design variables."""
    empty = XRayDomain(RadialDeficits())
    with pytest.raises(ValueError, match="design variable"):
        create_xray_gui(empty, show=False)


def test_single_variable_controller_has_no_projection_pairs() -> None:
    """A single-variable controller has no projection pair and no selectable sample."""
    domain = XRayDomain(
        RadialDeficits(),
        (DesignVariable("x", 0.0, 1.0, 0.25, 0.75),),
    )
    controller = create_xray_gui(domain, show=False)
    try:
        assert controller.axes == {}
        assert controller.select_nearest((0, 1), 0.0, 0.0) is None
    finally:
        controller.close()


def test_controller_retains_initial_evaluator_failure() -> None:
    """A failed initial evaluation keeps the controller usable and retains the error."""
    evaluator = _SwitchableEvaluator(fail=True)
    controller = create_xray_gui(XRayDomain(evaluator, metadata_variables()), show=False)
    try:
        assert controller.last_error is evaluator.error
        assert controller.runtime.projections == ()
    finally:
        controller.close()


def test_controller_retains_refresh_failure() -> None:
    """A failed refresh keeps the earlier projections and retains the original error."""
    evaluator = _SwitchableEvaluator()
    domain = XRayDomain(evaluator, metadata_variables(), number_samples_per_plot=8)
    controller = create_xray_gui(domain, show=False)
    try:
        retained = controller.runtime.projections
        evaluator.fail = True
        assert controller.refresh() == retained
        assert controller.last_error is evaluator.error
    finally:
        controller.close()


def test_controller_retains_optimization_failure() -> None:
    """A failed optimization commits no result and retains the original error."""
    evaluator = _SwitchableEvaluator()
    domain = XRayDomain(evaluator, metadata_variables(), number_samples_per_plot=8)
    controller = create_xray_gui(domain, show=False)
    try:
        evaluator.fail = True
        controller.optimize()
        assert controller.last_error is evaluator.error
        assert controller.runtime.optimization is None
    finally:
        controller.close()


def test_skipped_initial_evaluation_keeps_the_seeded_optimization() -> None:
    """Skipping the initial evaluation runs no model call and keeps the seeded result."""
    options = BoxSsoOptions(
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=1,
        number_samples=20,
        apply_leanness=LeannessPolicy.NEVER,
    )
    outcomes: dict[bool, tuple[np.ndarray, np.ndarray, int]] = {}
    for initial in (True, False):
        evaluator = _CountingDeficits()
        domain = XRayDomain(
            evaluator,
            (DesignVariable("x", -1, 1, -0.25, 0.25), DesignVariable("y", -1, 1, -0.25, 0.25)),
            (QuantityOfInterest("radius", upper=0.5),),
            number_samples_per_plot=12,
            optimization_options=options,
        )
        controller = create_xray_gui(
            domain, show=False, rng=5, synchronous_initial=False, initial_evaluation=initial
        )
        try:
            if not initial:
                assert controller.active_job is None
                assert evaluator.rows == []
                assert not controller.ready
            else:
                handle = controller.active_job
                assert handle is not None
                assert controller.job_service.wait(handle, 5)
                controller.poll_jobs()
            controller.optimize()
            assert controller.last_error is None
            assert controller.ready
            outcomes[initial] = (
                domain.solution_box.as_array(),
                controller.runtime.projections[0].samples,
                sum(evaluator.rows),
            )
        finally:
            controller.close()
    # The skip still draws the child seed of the skipped evaluation, so the later results
    # match. It only saves the 12 rows of the one initial projection.
    np.testing.assert_array_equal(outcomes[False][0], outcomes[True][0])
    np.testing.assert_array_equal(outcomes[False][1], outcomes[True][1])
    assert outcomes[False][2] == outcomes[True][2] - 12


def test_async_startup_uses_worker_and_exposes_cancel() -> None:
    """Background startup runs the model on a worker and enables the cancel action."""
    started, release = Event(), Event()
    evaluator_thread: list[int] = []
    domain = zero_measure_domain()

    def evaluate(samples: np.ndarray) -> np.ndarray:
        """Record the calling thread and wait for the test to release the call."""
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
        assert controller.window.buttons["cancel"].isEnabled()
        assert controller.cancel_background_job()
    finally:
        release.set()
        controller.close()


def test_session_accepts_a_new_controller_only_after_the_earlier_worker_returns() -> None:
    """A session accepts a new controller only after the earlier worker leaves the model."""
    entered, release = Event(), Event()
    lock = Lock()
    calls = {"active": 0, "most": 0}

    def measure(samples: np.ndarray) -> np.ndarray:
        """Count simultaneous calls and wait for the test to release the call."""
        with lock:
            calls["active"] += 1
            calls["most"] = max(calls["most"], calls["active"])
        try:
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test model was not released")
            return np.zeros((len(samples), 1))
        finally:
            with lock:
                calls["active"] -= 1

    domain = zero_measure_domain()
    domain.evaluator = measure
    session = XRaySession(domain)
    first = create_xray_gui(domain, session, show=False, synchronous_initial=False)
    handle = first.active_job
    try:
        assert handle is not None
        assert entered.wait(5)
        with pytest.raises(RuntimeError, match="still runs"):
            create_xray_gui(domain, session, show=False)
        assert first.active_job == handle
        # The native window close does not end the model call of the worker.
        first.window.close()
        with pytest.raises(RuntimeError, match="still runs"):
            create_xray_gui(domain, session, show=False)
        release.set()
        assert first.job_service.wait(handle, 5)
        second = create_xray_gui(domain, session, show=False)
        try:
            assert second.ready
        finally:
            second.close()
        assert calls["most"] == 1
    finally:
        release.set()
        first.close()


def test_native_close_shuts_down_the_job_service() -> None:
    """The native window close shuts down the job service."""
    controller = create_xray_gui(zero_measure_domain(), show=False)
    try:
        controller.window.close()
        with pytest.raises(RuntimeError, match="shut down"):
            controller.job_service.submit_projection_evaluation(controller.runtime)
    finally:
        controller.close()
