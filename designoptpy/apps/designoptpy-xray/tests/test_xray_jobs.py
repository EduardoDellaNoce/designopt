# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check background X-Ray jobs and controller result commitment.

Control model completion with synchronization signals and deadlines with a controlled clock.
Verify that isolated work leaves the live session unchanged until its controller commits the result.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from threading import Event, Thread

import numpy as np
import pytest

from designoptpy.core import DesignEvaluation, DesignEvaluator
from designoptpy.sso import BoxSsoOptions, LeannessPolicy
from designoptpy.sso.xray import (
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRayOptimizationResult,
    XRayProjectionResult,
    XRayResourceLimits,
    XRaySession,
)
from designoptpy.xray import create_xray_gui
from designoptpy.xray._jobs import (
    XRayJobCancelled,
    XRayJobCompleted,
    XRayJobFailed,
    XRayJobProgress,
    XRayJobService,
    XRayJobTimedOut,
)


class _DeficitEvaluator:
    """Return a repeatable radial performance deficit."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Evaluate one design batch with one sample per row.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        DesignEvaluation
            A DesignEvaluation containing squared radius minus 0.5 and zero physical
            columns.

        Notes
        -----
        The finite real unit-box samples have a known nonpositive acceptance boundary.
        """
        deficit = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(deficit, np.empty((samples.shape[0], 0)))


class _BlockingEvaluator(_DeficitEvaluator):
    """Block selected calls until a test releases the evaluator."""

    def __init__(self, *, block_after: int = 0) -> None:
        """Configure the number of calls allowed before blocking.

        Parameters
        ----------
        block_after : int, optional
            Nonnegative count of initial evaluator calls allowed before later calls wait for
            release.

        Returns
        -------
        None
            No value is returned. The instance stores block_after and three unset events.

        Notes
        -----
        A nonnegative block_after permits that many initial calls before later evaluations
        wait.
        """
        self.block_after = block_after
        self.calls = 0
        self.started = Event()
        self.release = Event()
        self.finished = Event()

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Block after the configured call count, then evaluate normally.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        DesignEvaluation
            The parent evaluator's DesignEvaluation; unreleased blocked calls raise
            TimeoutError after five seconds.

        Notes
        -----
        Call and completion signals make worker scheduling observable without
        timing-dependent sleeps.
        """
        self.calls += 1
        if self.calls > self.block_after:
            self.started.set()
            if not self.release.wait(5):
                raise TimeoutError("blocking evaluator was not released")
        try:
            return super().evaluate(samples)
        finally:
            self.finished.set()


class _FailingEvaluator:
    """Raise a repeatable worker exception."""

    def __init__(self) -> None:
        """Retain the controlled exception for the worker handoff check.

        No inputs.

        Returns
        -------
        None
            No value is returned. The instance owns one RuntimeError object.

        Notes
        -----
        Reusing the same exception permits identity checks across the worker handoff.
        """
        self.error = RuntimeError("worker model failed")

    def evaluate(self, _samples: np.ndarray) -> DesignEvaluation:
        """Raise the configured model failure.

        Parameters
        ----------
        _samples : np.ndarray
            Unused finite real design matrix accepted by the evaluator's batch interface.

        Returns
        -------
        DesignEvaluation
            No evaluation is returned; the stored RuntimeError always raises.

        Notes
        -----
        Sample contents are intentionally irrelevant to this controlled failure.
        """
        raise self.error


class _Clock:
    """Return a monotonic time in seconds that only the test advances."""

    def __init__(self) -> None:
        """Start at time zero.

        No inputs.

        Returns
        -------
        None
            No value is returned. The instance stores now=0.0.

        Notes
        -----
        Tests advance the clock explicitly to cross a deadline without a real-time delay.
        """
        self.now = 0.0

    def __call__(self) -> float:
        """Return the current controlled time.

        No inputs.

        Returns
        -------
        float
            The current captured now value, initially zero.

        Notes
        -----
        The caller must advance now monotonically when simulating production clock behavior.
        """
        return self.now


def _session(
    evaluator: DesignEvaluator,
    *,
    dimensions: int = 3,
    timeout_seconds: float = 3_600.0,
) -> XRaySession:
    """Create a small multi-projection session for job-service tests.

    Parameters
    ----------
    evaluator : DesignEvaluator
        Injected design evaluator providing the controlled finite-deficit or failure
        behavior.
    dimensions : int, optional
        Number of design variables, at least two for these projection-job fixtures.
    timeout_seconds : float, optional
        Positive stage or job deadline in seconds; controlled executors accept it without
        waiting.

    Returns
    -------
    XRaySession
        A session over the requested number of [-1,1] variables with inner bounds
        [-0.25,0.25].

    Notes
    -----
    Each projection requests five samples; positive finite timeout_seconds sets its
    cooperative job deadline.
    """
    variables = tuple(
        DesignVariable(f"x{index}", -1.0, 1.0, -0.25, 0.25) for index in range(dimensions)
    )
    domain = XRayDomain(
        evaluator,
        variables,
        (QuantityOfInterest("radius", upper=0.5),),
        number_samples_per_plot=5,
        resource_limits=XRayResourceLimits(maximum_wall_time_seconds=timeout_seconds),
    )
    return XRaySession(domain)


def test_projection_job_stops_at_its_first_check_after_the_deadline() -> None:
    """A passed deadline stops projection work, discards it, and frees the worker.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The first evaluator call blocks while the controlled clock passes the 30 s deadline. The
    check after that pair ends the job, so the three-pair job reports a timeout.

    Regression: expired projection work committing results or blocking subsequent jobs.
    """
    evaluator = _BlockingEvaluator()
    session = _session(evaluator, dimensions=3, timeout_seconds=30.0)
    clock = _Clock()
    service = XRayJobService(clock=clock)
    try:
        handle = service.submit_projection_evaluation(session, number_samples=2)
        assert evaluator.started.wait(5)
        clock.now = 30.0
        evaluator.release.set()
        assert service.wait(handle, 5)
        events = service.poll_events()
        timeout = next(event for event in events if isinstance(event, XRayJobTimedOut))
        assert timeout.handle == handle
        assert timeout.timeout_seconds == pytest.approx(30.0)
        assert not any(isinstance(event, XRayJobCompleted) for event in events)
        assert session.projections == ()
        assert not service.is_running()
        later = service.submit_projection_evaluation(session, number_samples=2)
        assert service.wait(later, 5)
        assert any(isinstance(event, XRayJobCompleted) for event in service.poll_events())
    finally:
        evaluator.release.set()
        service.shutdown()


def test_default_shutdown_does_not_wait_for_a_worker_past_its_deadline() -> None:
    """Closing after the deadline returns while the blocked model call still runs.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The controlled clock passes 30 seconds while the evaluator remains blocked.

    Regression: default shutdown waiting beyond the deadline for a blocked model call.
    """
    evaluator = _BlockingEvaluator()
    session = _session(evaluator, dimensions=2, timeout_seconds=30.0)
    clock = _Clock()
    service = XRayJobService(clock=clock)
    try:
        handle = service.submit_projection_evaluation(session, number_samples=2)
        assert evaluator.started.wait(5)
        clock.now = 31.0
        service.shutdown()
        assert service.is_running(handle)
        with pytest.raises(RuntimeError, match="shut down"):
            service.submit_projection_evaluation(session, number_samples=2)
        evaluator.release.set()
        assert service.wait(handle, 5)
        assert any(isinstance(event, XRayJobCancelled) for event in service.poll_events())
        assert session.projections == ()
    finally:
        evaluator.release.set()
        service.shutdown()


def test_projection_job_delivers_progress_without_exposing_partial_results() -> None:
    """Projection results stay isolated until the controller thread applies them.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Three variable pairs yield three work units; only the completion event owns the proposed
    results.

    Regression: projection workers exposing partial session results or losing monotonic progress.
    """
    session = _session(_DeficitEvaluator())
    service = XRayJobService()
    try:
        handle = service.submit_projection_evaluation(
            session,
            number_samples=4,
            rng=np.random.default_rng(4),
        )
        assert service.wait(handle, 5)
        assert session.projections == ()
        events = service.poll_events()
        progress = [event for event in events if isinstance(event, XRayJobProgress)]
        completed = [event for event in events if isinstance(event, XRayJobCompleted)]
        assert progress
        assert all(event.total == 3 and 0 <= event.completed <= 3 for event in progress)
        completed_work = [event.completed for event in progress]
        assert completed_work == sorted(completed_work)
        assert completed_work[-1] == 3
        assert len(completed) == 1
        assert isinstance(completed[0].result, XRayProjectionResult)
        assert len(completed[0].result.projections) == 3
    finally:
        service.shutdown()


def test_projection_job_cancellation_is_terminal_and_transactional() -> None:
    """Cancellation discards copied-session results and emits no success message.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The worker evaluates an isolated session. Cancellation discards that proposal and
    produces one terminal cancellation event.

    Regression: cancelled projection work emitting success or changing the live session.
    """
    evaluator = _BlockingEvaluator()
    session = _session(evaluator)
    service = XRayJobService()
    try:
        handle = service.submit_projection_evaluation(session, number_samples=3)
        assert evaluator.started.wait(5)
        assert service.cancel(handle)
        evaluator.release.set()
        assert service.wait(handle, 5)
        events = service.poll_events()
        assert any(isinstance(event, XRayJobCancelled) for event in events)
        assert not any(isinstance(event, XRayJobCompleted) for event in events)
        assert session.projections == ()
        assert not service.cancel(handle)
    finally:
        evaluator.release.set()
        service.shutdown()


def test_optimization_cancellation_stops_before_the_next_batch_and_hides_the_proposal() -> None:
    """A cancelled optimizer runs no further evaluator batch, and no proposal reaches the session.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The first evaluator batch blocks while the cancellation arrives. The blocked batch then
    finishes, and the check before the second batch ends the job, although ten iterations
    were scheduled. The live session keeps no optimization.

    Regression: a cancelled optimization runs its remaining model batches, or its proposal
    becomes visible in the live session.
    """
    evaluator = _BlockingEvaluator()
    session = _session(evaluator, dimensions=2)
    service = XRayJobService()
    options = BoxSsoOptions(
        maximum_exploration_iterations=5,
        maximum_consolidation_iterations=5,
        number_samples=20,
        apply_leanness=LeannessPolicy.NEVER,
    )
    try:
        handle = service.submit_optimization(session, options=options)
        assert evaluator.started.wait(5)
        assert service.cancel(handle)
        evaluator.release.set()
        assert service.wait(handle, 10)
        events = service.poll_events()
        assert any(isinstance(event, XRayJobCancelled) for event in events)
        assert not any(isinstance(event, XRayJobCompleted) for event in events)
        assert session.optimization is None
        assert evaluator.calls == 1
    finally:
        evaluator.release.set()
        service.shutdown()


def test_projection_failure_is_handed_off_without_committing_results() -> None:
    """A worker failure retains the supplied error and leaves live projection state unchanged.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    An exception is failure evidence rather than a projection result. The handoff retains
    its identity without changing live samples.

    Regression: worker failures losing exception identity or committing partial projections.
    """
    evaluator = _FailingEvaluator()
    session = _session(evaluator, dimensions=2)
    service = XRayJobService()
    try:
        failed = service.submit_projection_evaluation(session, number_samples=2)
        assert service.wait(failed, 5)
        failure = next(event for event in service.poll_events() if isinstance(event, XRayJobFailed))
        assert failure.error is evaluator.error
        assert not session.projections
    finally:
        service.shutdown()


def test_optimization_proposal_is_handed_off_without_live_commitment() -> None:
    """A completed worker optimization carries work evidence without changing the live box.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Two 30-sample stages plan 60 evaluations; the retained plan does not claim a hard
    optimizer deadline.

    Regression: worker optimization changing the live box before result commitment.
    """
    session = _session(_DeficitEvaluator(), dimensions=2)
    original_box = session.domain.solution_box
    options = BoxSsoOptions(
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=1,
        number_samples=30,
        apply_leanness=LeannessPolicy.NEVER,
    )
    service = XRayJobService()
    try:
        optimized = service.submit_optimization(
            session,
            options=options,
            rng=np.random.default_rng(8),
        )
        assert service.wait(optimized, 10)
        completion = next(
            event for event in service.poll_events() if isinstance(event, XRayJobCompleted)
        )
        assert isinstance(completion.result, XRayOptimizationResult)
        assert completion.result.work_plan.evaluation_count == 60
        assert session.optimization is None
        np.testing.assert_allclose(
            session.domain.solution_box.as_array(),
            original_box.as_array(),
            atol=1e-12,
        )
    finally:
        service.shutdown()


def test_shutdown_cancels_active_work_joins_worker_and_closes_service() -> None:
    """Shutdown waits deterministically and rejects every later submission.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Events hold the model until cancellation is observable. Joining the released worker
    proves shutdown completes its owned work.

    Regression: service shutdown leaving its worker active or allowing later submissions.
    """
    evaluator = _BlockingEvaluator()
    session = _session(evaluator, dimensions=2)
    service = XRayJobService()
    shutdown: Thread | None = None
    try:
        handle = service.submit_projection_evaluation(session, number_samples=2)
        assert evaluator.started.wait(5)
        shutdown = Thread(target=service.shutdown)
        shutdown.start()
        assert service.wait_for_cancellation(handle, 5)
        evaluator.release.set()
        shutdown.join(5)
        assert not shutdown.is_alive()
        assert service.wait(handle, 0)
        assert any(isinstance(event, XRayJobCancelled) for event in service.poll_events())
        with pytest.raises(RuntimeError):
            service.submit_projection_evaluation(session)
    finally:
        evaluator.release.set()
        if shutdown is not None:
            shutdown.join(5)
        service.shutdown()


def test_export_job_reports_its_published_folder_after_a_cancel_request(tmp_path: Path) -> None:
    """An export ignores cancellation and shutdown, and its final event names its folder.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for the written file.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The writer waits until the test has requested cancellation and shut the service down.
    The export publishes its file in its last step, so a late request cannot undo it. The
    final event must therefore report completion with the folder, not a cancellation.

    Regression: a written export reported as cancelled, which hides files that exist.
    """
    started, release = Event(), Event()

    def write(progress: Callable[[int, int], None]) -> Path:
        """Wait for the release signal, then write one file and return its folder.

        Parameters
        ----------
        progress : Callable[[int, int], None]
            Callback that receives the written and total file counts.

        Returns
        -------
        Path
            The temporary folder that holds the written file.
        """
        started.set()
        assert release.wait(5)
        (tmp_path / "file.txt").write_text("written", encoding="utf-8")
        progress(1, 1)
        return tmp_path

    service = XRayJobService()
    shutdown: Thread | None = None
    try:
        handle = service.submit_export(write, 1)
        assert started.wait(5)
        assert not service.cancel(handle)
        assert not service.runs_model()
        shutdown = Thread(target=service.shutdown)
        shutdown.start()
        # Shutdown records a cancellation request before it waits for the export.
        assert service.wait_for_cancellation(handle, 5)
        release.set()
        shutdown.join(5)
        assert not shutdown.is_alive()
        assert service.wait(handle, 0)
        events = service.poll_events()
        assert events[-1] == XRayJobCompleted(handle, tmp_path)
        assert (tmp_path / "file.txt").read_text(encoding="utf-8") == "written"
    finally:
        release.set()
        if shutdown is not None:
            shutdown.join(5)
        service.shutdown()


def test_controller_commits_worker_result_only_during_owner_thread_poll() -> None:
    """The controller leaves Matplotlib and live session state on its controller thread.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Matplotlib artists and live session state belong to the owner thread. Worker completion
    only queues an isolated proposal.

    Regression: background completion updating live plots before owner-thread polling.
    """
    evaluator = _BlockingEvaluator(block_after=1)
    session = _session(evaluator, dimensions=2)
    controller = create_xray_gui(
        session.domain,
        session,
        show=False,
        rng=np.random.default_rng(9),
    )
    try:
        prior = [projection.samples.copy() for projection in session.projections]
        prior_result = session.projection_result
        controller.window.buttons["update"].click()
        handle = controller.active_job
        assert handle is not None
        assert evaluator.started.wait(5)
        evaluator.release.set()
        assert controller.job_service.wait(handle, 5)
        for projection, samples in zip(session.projections, prior, strict=True):
            np.testing.assert_allclose(projection.samples, samples, atol=1e-12)
        assert session.projection_result is prior_result
        controller.poll_jobs()
        assert session.projection_result is not prior_result
        assert session.is_current("projection")
        assert {projection.dimensions for projection in session.projections} == {(0, 1)}
        assert any(
            not np.allclose(projection.samples, samples, atol=1e-12)
            for projection, samples in zip(session.projections, prior, strict=True)
        )
        assert controller.active_job is None

        errors: list[Exception] = []

        def _wrong_thread_poll() -> None:
            """Capture rejection when a thread other than the controller thread tries to apply
            a result.

            No inputs.

            Returns
            -------
            None
                No value is returned. Any polling exception is appended to the captured
                errors list.

            Notes
            -----
            The outer test checks the transferred error after joining the thread; thread
            exceptions cannot serve as main-thread assertions.
            """
            try:
                controller.poll_jobs()
            except Exception as error:
                errors.append(error)

        thread = Thread(target=_wrong_thread_poll)
        thread.start()
        thread.join(5)
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)
    finally:
        evaluator.release.set()
        controller.close()


def test_public_model_work_waits_for_the_active_background_job() -> None:
    """A setter, an evaluating refresh, or an optimization during a job changes nothing.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The job evaluates a copy of the earlier inputs with the same model object, so these
    synchronous methods refuse to run until it finishes.

    Regression: synchronous setters or evaluation racing with active background model work.
    """
    evaluator = _BlockingEvaluator(block_after=1)
    session = _session(evaluator, dimensions=2)
    controller = create_xray_gui(session.domain, session, show=False)
    try:
        controller.window.buttons["update"].click()
        handle = controller.active_job
        assert handle is not None
        assert evaluator.started.wait(5)
        box, revision = session.domain.solution_box.as_array(), session.domain.revision
        for request in (
            partial(controller.set_solution_box, 0, -0.1, 0.1),
            partial(controller.set_qoi_active, 0, False),
            controller.refresh,
            controller.optimize,
        ):
            with pytest.raises(RuntimeError, match="background job"):
                request()
        np.testing.assert_allclose(session.domain.solution_box.as_array(), box, atol=1e-12)
        assert session.domain.revision == revision
        assert session.domain.quantities_of_interest[0].active
        evaluator.release.set()
        assert controller.job_service.wait(handle, 5)
        controller.poll_jobs()
        assert controller.ready
        controller.set_solution_box(0, -0.1, 0.1)
        np.testing.assert_allclose(
            session.domain.solution_box.as_array()[:, 0], [-0.1, 0.1], atol=1e-12
        )
    finally:
        evaluator.release.set()
        controller.close()


def test_controller_optimization_handoff_chains_a_projection_job() -> None:
    """An applied optimization updates controls before asynchronously refreshing.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Committing the box precedes a distinct projection job on the updated inputs.

    Regression: committed optimization failing to schedule replacement projections.
    """
    session = _session(_DeficitEvaluator(), dimensions=2)
    session.domain.optimization_options = BoxSsoOptions(
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=1,
        number_samples=20,
        apply_leanness=LeannessPolicy.NEVER,
    )
    controller = create_xray_gui(session.domain, session, show=False)
    try:
        controller.window.buttons["optimize"].click()
        optimization_handle = controller.active_job
        assert optimization_handle is not None
        assert controller.job_service.wait(optimization_handle, 10)
        controller.poll_jobs()
        assert session.optimization is not None
        projection_handle = controller.active_job
        assert projection_handle is not None
        assert projection_handle != optimization_handle
        assert controller.job_service.wait(projection_handle, 5)
        controller.poll_jobs()
        assert controller.active_job is None
        assert session.projections
    finally:
        controller.close()


def test_controller_close_cancels_and_joins_its_active_worker() -> None:
    """Controller close performs repeatable service shutdown before returning.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A helper releases the blocked model after cancellation. The joined worker proves close
    completed its service shutdown.

    Regression: controller close returning before cancellation and worker termination.
    """
    evaluator = _BlockingEvaluator(block_after=1)
    session = _session(evaluator, dimensions=2)
    controller = create_xray_gui(session.domain, session, show=False)
    release: Thread | None = None
    try:
        controller.window.buttons["update"].click()
        handle = controller.active_job
        assert handle is not None
        assert evaluator.started.wait(5)
        cancellation_observed = Event()

        def _release_after_cancel() -> None:
            """Release work after close requests cancellation, without thread assertions.

            No inputs.

            Returns
            -------
            None
                No value is returned. The captured event records cancellation and the
                evaluator release is always set.

            Notes
            -----
            A bounded wait avoids deadlock if cancellation is never requested.
            """
            if controller.job_service.wait_for_cancellation(handle, 5):
                cancellation_observed.set()
            evaluator.release.set()

        release = Thread(target=_release_after_cancel)
        release.start()
        controller.close()
        release.join(5)
        assert not release.is_alive()
        assert cancellation_observed.is_set()
        assert controller.job_service.wait(handle, 0)
        assert not controller.job_service.is_running(handle)
        controller.close()
    finally:
        evaluator.release.set()
        if release is not None:
            release.join(5)
        controller.close()


def test_synchronous_and_background_startup_draw_the_same_samples_from_one_seed() -> None:
    """Controllers seeded with 11 draw equal first samples with and without a worker.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Both paths draw one child seed from the controller generator for the computation, so the
    samples do not depend on whether a display requested background work.

    Regression: startup scheduling changing samples drawn from an identical seed.
    """
    synchronous = create_xray_gui(
        _session(_DeficitEvaluator(), dimensions=2).domain,
        show=False,
        rng=np.random.default_rng(11),
        synchronous_initial=True,
    )
    background = create_xray_gui(
        _session(_DeficitEvaluator(), dimensions=2).domain,
        show=False,
        rng=np.random.default_rng(11),
        synchronous_initial=False,
    )
    try:
        handle = background.active_job
        assert handle is not None
        assert background.job_service.wait(handle, 5)
        background.poll_jobs()
        assert background.runtime.projections
        np.testing.assert_array_equal(
            background.runtime.projections[0].samples,
            synchronous.runtime.projections[0].samples,
        )
    finally:
        synchronous.close()
        background.close()


@pytest.mark.parametrize("operation", ["projection", "optimization"])
def test_sync_and_worker_results_share_numerical_and_commit_behavior(operation: str) -> None:
    """Seeded synchronous and isolated jobs produce the same retained model results.

    Parameters
    ----------
    operation : str
        Job kind compared with synchronous execution: projection or optimization.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Projection samples or optimization traces agree after committing the isolated result.

    Regression: worker execution changing seeded numerical results or bypassing explicit commitment.
    """
    synchronous = _session(_DeficitEvaluator(), dimensions=2)
    queued = _session(_DeficitEvaluator(), dimensions=2)
    options = BoxSsoOptions(
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=1,
        number_samples=20,
        apply_leanness=LeannessPolicy.NEVER,
    )
    service = XRayJobService()
    try:
        if operation == "projection":
            synchronous.evaluate_projections(rng=np.random.default_rng(17))
            handle = service.submit_projection_evaluation(queued, rng=np.random.default_rng(17))
        else:
            synchronous.optimize(options=options, rng=np.random.default_rng(17))
            handle = service.submit_optimization(
                queued, options=options, rng=np.random.default_rng(17)
            )
        assert service.wait(handle, 10)
        completed = next(
            event for event in service.poll_events() if isinstance(event, XRayJobCompleted)
        )
        assert queued.projections == ()
        assert queued.optimization is None
        np.testing.assert_allclose(queued.domain.solution_box.lower, [-0.25, -0.25], atol=1e-12)
        queued.commit_result(completed.result)
        np.testing.assert_allclose(
            queued.domain.solution_box.as_array(),
            synchronous.domain.solution_box.as_array(),
            atol=1e-12,
        )
        if operation == "projection":
            assert queued.projection_result is not None
            assert synchronous.projection_result is not None
            assert queued.projection_result.work_plan == synchronous.projection_result.work_plan
            assert queued.is_current("projection")
            np.testing.assert_allclose(
                queued.projections[0].samples, synchronous.projections[0].samples, atol=1e-12
            )
            np.testing.assert_allclose(
                queued.projections[0].score, synchronous.projections[0].score, atol=1e-12
            )
            np.testing.assert_allclose(
                queued.projections[0].performance_deficit,
                synchronous.projections[0].performance_deficit,
                atol=1e-12,
            )
        else:
            assert queued.optimization_result is not None
            assert synchronous.optimization_result is not None
            assert queued.optimization_result.work_plan == synchronous.optimization_result.work_plan
            assert queued.is_current("optimization")
            assert queued.optimization is not None and synchronous.optimization is not None
            np.testing.assert_allclose(
                [item.measure_after_trim for item in queued.optimization.iterations],
                [item.measure_after_trim for item in synchronous.optimization.iterations],
                atol=1e-12,
            )
    finally:
        service.shutdown()
