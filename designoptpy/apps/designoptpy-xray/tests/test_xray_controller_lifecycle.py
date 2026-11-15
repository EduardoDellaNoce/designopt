# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check X-Ray controller creation, retained failures, startup choices, and closure.

The controller requires a domain with at least one design variable. A model failure leaves a
usable controller and keeps the original exception as its last error. Construction can skip the
initial evaluation without changing a seeded result. Window closure shuts down the background
job service, which runs model work on a worker thread.
"""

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
    """Provide valid initial data or one controlled model failure without patching methods."""

    def __init__(self, *, fail: bool = False) -> None:
        """Select initial availability and retain the exception raised during evaluation.

        Parameters
        ----------
        fail : bool, optional
            Whether evaluation starts unavailable and raises the retained model error.

        Returns
        -------
        None
            No value is returned. The instance stores fail and one RuntimeError.

        Notes
        -----
        Retained exception identity distinguishes the original model error from a
        replacement wrapper error.
        """
        self.fail = fail
        self.error = RuntimeError("model unavailable")

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Raise the controlled exception when unavailable; otherwise return radial deficits.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        DesignEvaluation
            The parent's radial DesignEvaluation when fail is False.

        Raises
        ------
        RuntimeError
            The retained exception when fail is True.

        Notes
        -----
        Switching availability leaves the domain and previously computed evidence intact.
        """
        if self.fail:
            raise self.error
        return super().evaluate(samples)


class _CountingDeficits(RadialDeficits):
    """Return radial deficits and record the number of rows of each model call."""

    def __init__(self) -> None:
        """Start with an empty call record.

        No inputs.

        Returns
        -------
        None
            No value is returned. The instance stores an empty ``rows`` list.
        """
        self.rows: list[int] = []

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Record the row count and return the radial deficits of the parent class.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and two columns.

        Returns
        -------
        DesignEvaluation
            Squared radius minus 0.5 as the one performance deficit.
        """
        self.rows.append(len(samples))
        return super().evaluate(samples)


def test_controller_requires_a_domain() -> None:
    """Reject an input that cannot provide X-Ray domain configuration.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The public factory requires an XRayDomain configuration object.

    Regression: invalid factory inputs losing a domain-specific diagnostic.
    """
    with pytest.raises(TypeError, match="XRayDomain"):
        create_xray_gui(object(), show=False)  # type: ignore[arg-type]


def test_controller_requires_at_least_one_design_variable() -> None:
    """Reject an empty variable set because no solution bounds can be displayed.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    An empty variable list has no solution-bound record to display. The factory rejects that
    configuration before building controls.

    Regression: empty design-variable domains producing unusable controllers.
    """
    empty = XRayDomain(RadialDeficits())
    with pytest.raises(ValueError, match="design variable"):
        create_xray_gui(empty, show=False)


def test_single_variable_controller_has_no_projection_pairs() -> None:
    """A single variable has no two-variable projection and therefore no selectable sample.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Two-variable projections require two distinct indices. One design variable therefore has
    no pair or selectable projection sample.

    Regression: single-variable controllers inventing a pair or exposing selectable samples.
    """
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
    """A failed initial evaluation returns a usable controller with the original error.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The controller keeps the exact exception for diagnosis. Failed evaluation supplies no
    completed projection evidence.

    Regression: initial model errors escaping controller creation or producing projection evidence.
    """
    evaluator = _SwitchableEvaluator(fail=True)
    controller = create_xray_gui(XRayDomain(evaluator, metadata_variables()), show=False)
    try:
        assert controller.last_error is evaluator.error
        assert controller.runtime.projections == ()
    finally:
        controller.close()


def test_controller_retains_refresh_failure() -> None:
    """A failed evaluation keeps the earlier projections drawn and retains its exception.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A failed replacement supplies no complete new evidence. The controller therefore keeps
    the earlier projections and the original error.

    Regression: failed refreshes discarding retained projections or losing the original exception.
    """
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
    """A model failure prevents optimization commitment and remains available to the caller.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A failing model supplies no acceptable optimization proposal. The controller retains the
    exact exception without committing an optimization result.

    Regression: failed optimization committing a result or losing the original model exception.
    """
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
    """A controller without the initial evaluation optimizes to the same seeded result.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The default controller evaluates its one projection of 12 samples and then optimizes.
    The other controller skips that evaluation, submits no job, and calls the model on 12
    fewer rows. It still draws the child seed of the skipped evaluation, so both optimizations
    and the projections after them use the same child seeds and give the same samples.

    Regression: a skip that changes a seeded result, or that still evaluates the model.
    """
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
    np.testing.assert_array_equal(outcomes[False][0], outcomes[True][0])
    np.testing.assert_array_equal(outcomes[False][1], outcomes[True][1])
    assert outcomes[False][2] == outcomes[True][2] - 12


def test_async_startup_uses_worker_and_exposes_cancel() -> None:
    """A blocked first model call leaves an available window and cancel action.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Events hold the initial model call while the owner thread remains available. The cancel
    control must work during that call.

    Regression: asynchronous startup blocking the owner thread or hiding cancellation.
    """
    started, release = Event(), Event()
    evaluator_thread: list[int] = []
    domain = zero_measure_domain()

    def evaluate(samples: np.ndarray) -> np.ndarray:
        """Wait for controlled release while recording the executing thread.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        np.ndarray
            One zero raw-response column per design, with shape (n_samples, 1).

        Raises
        ------
        RuntimeError
            If the controlled release event remains unset after five seconds.

        Notes
        -----
        The thread identifier distinguishes model work from the controller's owner thread.
        """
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
    """A second controller cannot call the model while an earlier worker still runs it.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Two events control the model: the worker sets ``entered`` inside its model call and then
    waits for ``release``. A replacement while the first window is open, and a new
    controller after the native window close, both raise RuntimeError. After the release, a
    new controller works, and the model never ran twice at the same time.

    Regression: replacement controllers calling a model still owned by an earlier worker.
    """
    entered, release = Event(), Event()
    lock = Lock()
    calls = {"active": 0, "most": 0}

    def measure(samples: np.ndarray) -> np.ndarray:
        """Count simultaneous calls and hold the worker call until the test releases it.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        np.ndarray
            One zero raw-response column per design after release.

        Notes
        -----
        A lock protects active counters, and finally restores the active count even when
        evaluation raises.
        """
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
    """The window-manager close event rejects all subsequent jobs.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The native close event owns the same service teardown as explicit controller close.
    Closed services reject new submissions.

    Regression: native window closure leaving the job service open to submissions.
    """
    controller = create_xray_gui(zero_measure_domain(), show=False)
    try:
        controller.window.close()
        with pytest.raises(RuntimeError, match="shut down"):
            controller.job_service.submit_projection_evaluation(controller.runtime)
    finally:
        controller.close()
