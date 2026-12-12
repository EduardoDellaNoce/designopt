# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check background X-Ray jobs and the controller's commit of worker results."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from threading import Event, Thread

import numpy as np
import pytest
from xray_domains import wait_for_entry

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
        """Return squared radius minus 0.5 and no physical columns."""
        deficit = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(deficit, np.empty((samples.shape[0], 0)))


class _BlockingEvaluator(_DeficitEvaluator):
    """Block selected calls until a test releases the evaluator."""

    def __init__(self, *, block_after: int = 0) -> None:
        """Allow block_after calls before later calls wait for release."""
        self.block_after = block_after
        self.calls = 0
        self.started = Event()
        self.release = Event()
        self.finished = Event()

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Wait for release after block_after calls, then evaluate normally."""
        self.calls += 1
        if self.calls > self.block_after:
            self.started.set()
            self.release.wait()
        try:
            return super().evaluate(samples)
        finally:
            self.finished.set()


class _FailingEvaluator:
    """Raise a repeatable worker exception."""

    def __init__(self) -> None:
        """Create the one error that every call raises."""
        self.error = RuntimeError("worker model failed")

    def evaluate(self, _samples: np.ndarray) -> DesignEvaluation:
        """Raise the stored error."""
        raise self.error


class _Clock:
    """Return a monotonic time in seconds that only the test advances."""

    def __init__(self) -> None:
        """Start at time zero."""
        self.now = 0.0

    def __call__(self) -> float:
        """Return the current controlled time."""
        return self.now


def _session(
    evaluator: DesignEvaluator,
    *,
    dimensions: int = 3,
    timeout_seconds: float = 3_600.0,
) -> XRaySession:
    """Create a session of [-1, 1] variables with five samples per projection."""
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
    """A passed deadline stops projection work, discards it, and frees the worker."""
    evaluator = _BlockingEvaluator()
    session = _session(evaluator, dimensions=3, timeout_seconds=30.0)
    clock = _Clock()
    service = XRayJobService(clock=clock)
    try:
        handle = service.submit_projection_evaluation(session, number_samples=2)
        wait_for_entry(evaluator.started, service, handle)
        # The first pair passes the 30 s deadline, so the check after it ends the 3-pair job.
        clock.now = 30.0
        evaluator.release.set()
        assert service.wait(handle)
        events = service.poll_events()
        timeout = next(event for event in events if isinstance(event, XRayJobTimedOut))
        assert timeout.handle == handle
        assert timeout.timeout_seconds == pytest.approx(30.0)
        assert not any(isinstance(event, XRayJobCompleted) for event in events)
        assert session.projections == ()
        assert not service.is_running()
        later = service.submit_projection_evaluation(session, number_samples=2)
        assert service.wait(later)
        assert any(isinstance(event, XRayJobCompleted) for event in service.poll_events())
    finally:
        evaluator.release.set()
        service.shutdown()


def test_default_shutdown_does_not_wait_for_a_worker_past_its_deadline() -> None:
    """Default shutdown returns after the deadline while a blocked model call still runs."""
    evaluator = _BlockingEvaluator()
    session = _session(evaluator, dimensions=2, timeout_seconds=30.0)
    clock = _Clock()
    service = XRayJobService(clock=clock)
    try:
        handle = service.submit_projection_evaluation(session, number_samples=2)
        wait_for_entry(evaluator.started, service, handle)
        clock.now = 31.0
        service.shutdown()
        assert service.is_running(handle)
        with pytest.raises(RuntimeError, match="shut down"):
            service.submit_projection_evaluation(session, number_samples=2)
        evaluator.release.set()
        assert service.wait(handle)
        assert any(isinstance(event, XRayJobCancelled) for event in service.poll_events())
        assert session.projections == ()
    finally:
        evaluator.release.set()
        service.shutdown()


def test_projection_job_delivers_progress_without_exposing_partial_results() -> None:
    """A projection job reports ordered progress and changes the live session in no way."""
    session = _session(_DeficitEvaluator())
    service = XRayJobService()
    try:
        handle = service.submit_projection_evaluation(
            session,
            number_samples=4,
            rng=np.random.default_rng(4),
        )
        assert service.wait(handle)
        assert session.projections == ()
        events = service.poll_events()
        progress = [event for event in events if isinstance(event, XRayJobProgress)]
        completed = [event for event in events if isinstance(event, XRayJobCompleted)]
        assert progress
        # Three variable pairs give three work units.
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
    """A cancelled projection job emits no success and changes the live session in no way."""
    evaluator = _BlockingEvaluator()
    session = _session(evaluator)
    service = XRayJobService()
    try:
        handle = service.submit_projection_evaluation(session, number_samples=3)
        wait_for_entry(evaluator.started, service, handle)
        assert service.cancel(handle)
        evaluator.release.set()
        assert service.wait(handle)
        events = service.poll_events()
        assert any(isinstance(event, XRayJobCancelled) for event in events)
        assert not any(isinstance(event, XRayJobCompleted) for event in events)
        assert session.projections == ()
        assert not service.cancel(handle)
    finally:
        evaluator.release.set()
        service.shutdown()


def test_optimization_cancellation_stops_before_the_next_batch_and_hides_the_proposal() -> None:
    """A cancelled optimization runs no further batch and hides its proposal."""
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
        wait_for_entry(evaluator.started, service, handle)
        assert service.cancel(handle)
        evaluator.release.set()
        assert service.wait(handle)
        events = service.poll_events()
        assert any(isinstance(event, XRayJobCancelled) for event in events)
        assert not any(isinstance(event, XRayJobCompleted) for event in events)
        assert session.optimization is None
        # Ten iterations were scheduled; the check before the second batch ends the job.
        assert evaluator.calls == 1
    finally:
        evaluator.release.set()
        service.shutdown()


def test_projection_failure_is_handed_off_without_committing_results() -> None:
    """A worker failure hands off the original error and commits no projection."""
    evaluator = _FailingEvaluator()
    session = _session(evaluator, dimensions=2)
    service = XRayJobService()
    try:
        failed = service.submit_projection_evaluation(session, number_samples=2)
        assert service.wait(failed)
        failure = next(event for event in service.poll_events() if isinstance(event, XRayJobFailed))
        assert failure.error is evaluator.error
        assert not session.projections
    finally:
        service.shutdown()


def test_optimization_proposal_is_handed_off_without_live_commitment() -> None:
    """A worker optimization hands off its proposal without changing the live box."""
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
        assert service.wait(optimized)
        completion = next(
            event for event in service.poll_events() if isinstance(event, XRayJobCompleted)
        )
        assert isinstance(completion.result, XRayOptimizationResult)
        # Two stages of 30 samples each.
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
    """Shutdown cancels active work, joins the worker, and rejects later submissions."""
    evaluator = _BlockingEvaluator()
    session = _session(evaluator, dimensions=2)
    service = XRayJobService()
    shutdown: Thread | None = None
    try:
        handle = service.submit_projection_evaluation(session, number_samples=2)
        wait_for_entry(evaluator.started, service, handle)
        shutdown = Thread(target=service.shutdown)
        shutdown.start()
        assert service.wait_for_cancellation(handle)
        evaluator.release.set()
        shutdown.join()
        assert not shutdown.is_alive()
        assert service.wait(handle, 0)
        assert any(isinstance(event, XRayJobCancelled) for event in service.poll_events())
        with pytest.raises(RuntimeError):
            service.submit_projection_evaluation(session)
    finally:
        evaluator.release.set()
        if shutdown is not None:
            shutdown.join()
        service.shutdown()


def test_export_job_reports_its_published_folder_after_a_cancel_request(tmp_path: Path) -> None:
    """An export ignores cancel and shutdown requests and reports its published folder."""
    started, release = Event(), Event()

    def write(progress: Callable[[int, int], None]) -> Path:
        """Wait for the release, then write one file and return its folder."""
        started.set()
        assert release.wait()
        (tmp_path / "file.txt").write_text("written", encoding="utf-8")
        progress(1, 1)
        return tmp_path

    service = XRayJobService()
    shutdown: Thread | None = None
    try:
        handle = service.submit_export(write, 1)
        wait_for_entry(started, service, handle)
        assert not service.cancel(handle)
        assert not service.runs_model()
        shutdown = Thread(target=service.shutdown)
        shutdown.start()
        # Shutdown records a cancellation request before it waits for the export.
        assert service.wait_for_cancellation(handle)
        release.set()
        shutdown.join()
        assert not shutdown.is_alive()
        assert service.wait(handle, 0)
        events = service.poll_events()
        assert events[-1] == XRayJobCompleted(handle, tmp_path)
        assert (tmp_path / "file.txt").read_text(encoding="utf-8") == "written"
    finally:
        release.set()
        if shutdown is not None:
            shutdown.join()
        service.shutdown()


def test_controller_commits_worker_result_only_during_owner_thread_poll() -> None:
    """The controller commits a worker result only when its owner thread polls."""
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
        wait_for_entry(evaluator.started, controller.job_service, handle)
        evaluator.release.set()
        assert controller.job_service.wait(handle)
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
            """Poll from another thread and record the raised error."""
            try:
                controller.poll_jobs()
            except Exception as error:
                errors.append(error)

        thread = Thread(target=_wrong_thread_poll)
        thread.start()
        thread.join()
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)
    finally:
        evaluator.release.set()
        controller.close()


def test_public_model_work_waits_for_the_active_background_job() -> None:
    """Setters, refresh, and optimization are rejected while a background job runs."""
    evaluator = _BlockingEvaluator(block_after=1)
    session = _session(evaluator, dimensions=2)
    controller = create_xray_gui(session.domain, session, show=False)
    try:
        controller.window.buttons["update"].click()
        handle = controller.active_job
        assert handle is not None
        wait_for_entry(evaluator.started, controller.job_service, handle)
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
        assert controller.job_service.wait(handle)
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
    """An applied optimization starts a separate projection job on the new box."""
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
        assert controller.job_service.wait(optimization_handle)
        controller.poll_jobs()
        assert session.optimization is not None
        projection_handle = controller.active_job
        assert projection_handle is not None
        assert projection_handle != optimization_handle
        assert controller.job_service.wait(projection_handle)
        controller.poll_jobs()
        assert controller.active_job is None
        assert session.projections
    finally:
        controller.close()


def test_controller_close_cancels_and_joins_its_active_worker() -> None:
    """Controller close cancels and joins its active worker before it returns."""
    evaluator = _BlockingEvaluator(block_after=1)
    session = _session(evaluator, dimensions=2)
    controller = create_xray_gui(session.domain, session, show=False)
    release: Thread | None = None
    try:
        controller.window.buttons["update"].click()
        handle = controller.active_job
        assert handle is not None
        wait_for_entry(evaluator.started, controller.job_service, handle)
        cancellation_observed = Event()

        def _release_after_cancel() -> None:
            """Release the model after close requests cancellation."""
            if controller.job_service.wait_for_cancellation(handle):
                cancellation_observed.set()
            evaluator.release.set()

        release = Thread(target=_release_after_cancel)
        release.start()
        controller.close()
        release.join()
        assert not release.is_alive()
        assert cancellation_observed.is_set()
        assert controller.job_service.wait(handle, 0)
        assert not controller.job_service.is_running(handle)
        controller.close()
    finally:
        evaluator.release.set()
        if release is not None:
            release.join()
        controller.close()


def test_synchronous_and_background_startup_draw_the_same_samples_from_one_seed() -> None:
    """Synchronous and background startup draw the same samples from one seed."""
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
        assert background.job_service.wait(handle)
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
    """Seeded worker jobs give the synchronous results only after an explicit commit."""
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
        assert service.wait(handle)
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
