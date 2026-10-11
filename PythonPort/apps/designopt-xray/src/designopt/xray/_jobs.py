"""Run X-Ray model jobs on a background worker thread.

A thread executes code independently within the same Python process.
The worker runs model calculations while the controller handles the window.
A queue stores messages until the controller reads them.
Committing a result means accepting it into the live session after validation.

Send read-only progress and completion records through a queue. Evaluate a separate session with
copied domain configuration.
The live controller session therefore remains unchanged until the controller commits a completed
result.

The worker and controller can make progress independently. This overlapping progress is concurrency.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from queue import Empty, SimpleQueue
from threading import Event, Lock, Timer

import numpy as np

from designopt.sso.models import (
    BoxSsoOptions,
    RequirementSpace,
)
from designopt.sso.xray import (
    XRayEvaluationCancelledError,
    XRayOptimizationResult,
    XRayProjectionResult,
    XRaySession,
)

XRayOptimizationJobResult = XRayOptimizationResult
XRayProjectionJobResult = XRayProjectionResult


class XRayJobKind(Enum):
    """Identify projection evaluation or box optimization in worker messages.

    The controller uses this operation kind to report progress and apply the returned evidence.
    """

    PROJECTION_EVALUATION = "projection-evaluation"
    OPTIMIZATION = "optimization"


@dataclass(frozen=True, slots=True)
class XRayJobHandle:
    """Stable identifier returned for one submitted background job.

    Attributes
    ----------
    identifier : int
        Integer identifier that increases with each submission to this service.
    kind : XRayJobKind
        Operation identified by this job record.
    """

    identifier: int
    kind: XRayJobKind


@dataclass(frozen=True, slots=True)
class XRayWorkerDiagnostics:
    """Report configured functions still running after cancellation, timeout, or window closure.

    A completion event can occur before its configured function returns. A remaining configured
    function can delay
    interpreter exit.
    This service cannot forcibly stop Python threads.

    Attributes
    ----------
    closed : bool
        Whether shutdown has rejected future submissions.
    residual_callbacks : tuple[XRayJobHandle, ...]
        Jobs whose worker function has not returned, including ordinary active work.
    timed_out_callbacks : tuple[XRayJobHandle, ...]
        Residual jobs whose supervisory deadline has already published a timeout.
    interpreter_exit_may_wait : bool
        Whether Python process exit may wait for a residual worker function.

    Notes
    -----
    A deadline publishes a terminal job event without stopping its Python function.
    Separate worker-completion signals therefore measure resource ownership more accurately than
    job-completion events alone.
    """

    closed: bool
    residual_callbacks: tuple[XRayJobHandle, ...]
    timed_out_callbacks: tuple[XRayJobHandle, ...]
    interpreter_exit_may_wait: bool


type XRayJobResult = XRayProjectionJobResult | XRayOptimizationJobResult


@dataclass(frozen=True, slots=True)
class XRayJobProgress:
    """Progress message emitted by a running job.

    Attributes
    ----------
    handle : XRayJobHandle
        Job producing this progress update.
    completed : int
        Completed work units.
    total : int
        Total work units expected for the job.

    Notes
    -----
    Projection work units count completed design-variable pairs. Optimization uses one unit:
    zero before computation and one after it returns. Optimization progress does not report
    completed iterations or evaluator rows. Its intermediate work remains unavailable here.
    """

    handle: XRayJobHandle
    completed: int
    total: int


@dataclass(frozen=True, slots=True)
class XRayJobCompleted:
    """Final success message carrying an isolated result.

    Attributes
    ----------
    handle : XRayJobHandle
        Job that completed successfully.
    result : XRayJobResult
        Operation result ready to be committed on the controller thread.
    """

    handle: XRayJobHandle
    result: XRayJobResult


@dataclass(frozen=True, slots=True)
class XRayJobFailed:
    """Final failure message carrying the worker exception.

    Attributes
    ----------
    handle : XRayJobHandle
        Job that failed.
    error : Exception
        Exception raised by evaluator or optimizer code.
    """

    handle: XRayJobHandle
    error: Exception


@dataclass(frozen=True, slots=True)
class XRayJobCancelled:
    """Final message for a cancelled or discarded job.

    Cancellation takes effect when the worker next checks the cancellation request.

    Attributes
    ----------
    handle : XRayJobHandle
        Job whose cancellation request was observed.
    """

    handle: XRayJobHandle


@dataclass(frozen=True, slots=True)
class XRayJobTimedOut:
    """Report a deadline expiry and discard any later worker result.

    Request cancellation and release the active job slot when the deadline expires.
    The Python configured function can continue because the service cannot forcibly stop a thread.
    New submissions remain blocked until that timed-out configured function returns.

    Attributes
    ----------
    handle : XRayJobHandle
        Job whose supervisory deadline expired.
    timeout_seconds : float
        Configured deadline in seconds. This records the policy, not measured execution time.
    """

    handle: XRayJobHandle
    timeout_seconds: float


type XRayJobEvent = (
    XRayJobProgress | XRayJobCompleted | XRayJobFailed | XRayJobCancelled | XRayJobTimedOut
)
type _JobOperation = Callable[
    [Callable[[], bool], Callable[[int, int], None]],
    XRayJobResult,
]


@dataclass(slots=True)
class _JobState:
    """Store synchronization events and deadline state for one submitted job.

    Separate job completion from configured function completion because a timeout can occur while
    configured function code
    continues.
    Synchronization events are flags that threads set or wait for to coordinate their work.
    """

    handle: XRayJobHandle
    cancel_requested: Event
    done: Event
    timeout_seconds: float
    worker_finished: Event = field(default_factory=Event)
    timeout_timer: Timer | None = None
    terminal_published: bool = False
    timed_out: bool = False


class XRayJobService:
    """Run at most one isolated X-Ray model job on a worker thread.

    Keep the submitted live session unchanged. The caller reads queue events and decides whether to
    commit the result.
    Projection evaluation checks cancellation between variable pairs.
    Optimization cannot stop internally; cancellation discards its result after the optimizer
    returns.
    Deadline events also discard late results without terminating configured function code.
    The worker thread runs calculations independently within the same Python process.
    Queue messages transfer progress and complete results to the controller.
    Committing means validating and storing a complete result in the live session.
    """

    def __init__(
        self,
        *,
        timer_factory: Callable[..., Timer] = Timer,
    ) -> None:
        """Create an idle service with a caller-configurable deadline scheduler.

        The scheduler creates a timer that calls the timeout function after the allowed seconds.

        A function that the timer calls after its deadline is a callback.

        Parameters
        ----------
        timer_factory : callable, optional
            Scheduler constructed with the deadline seconds, callback, and callback arguments.
            Its result must provide start, cancel, and a writable daemon flag, like threading.Timer.
            Inject a controlled scheduler to test deadline behavior without elapsed-time assertions.

        Notes
        -----
        One executor worker prevents concurrent model jobs within this service. A lock protects
        submission and terminal publication; the queue transfers records to the controller thread.
        """
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="xray-job")
        self._events: SimpleQueue[XRayJobEvent] = SimpleQueue()
        self._lock = Lock()
        self._states: dict[int, _JobState] = {}
        self._active: _JobState | None = None
        self._next_identifier = 1
        self._closed = False
        self._timer_factory = timer_factory

    def submit_projection_evaluation(
        self,
        session: XRaySession,
        *,
        number_samples: int | None = None,
        requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
        rng: np.random.Generator | None = None,
    ) -> XRayJobHandle:
        """Queue projection evaluation with a copy of the domain configuration.

        Check the work plan before submission. Create an isolated session inside the worker and
        report progress between variable pairs.
        The worker never writes projection results into the submitted live session.

        Parameters
        ----------
        session : XRaySession
            Live session whose domain configuration is copied for the worker. Its result
            fields are never changed by the worker.
        number_samples : int | None
            Optional samples per projection; ``None`` uses domain policy.
        requirement_space : RequirementSpace
            Requirement-label combination policy.
        rng : numpy.random.Generator | None
            Worker-owned random generator. A new generator is used when omitted.

        Returns
        -------
        XRayJobHandle
            Job identifier used for cancellation and completion waiting.

        Raises
        ------
        ValueError
            If the session's projection work plan exceeds its configured limits.
        RuntimeError
            If the service is closed, another job is active, or a timed-out function still runs.

        Notes
        -----
        Domain snapshots isolate configuration and result arrays, but can retain the caller's model
        function. Hidden model state and allocations remain the caller's responsibility.
        A supplied generator belongs to this worker until its function returns.
        """
        work_plan = session.plan_projection_evaluation(number_samples)
        domain = session.domain.snapshot()
        worker_rng = np.random.default_rng() if rng is None else rng

        def _operation(
            cancel_requested: Callable[[], bool],
            progress_callback: Callable[[int, int], None],
        ) -> XRayJobResult:
            """Evaluate projections on an isolated runtime."""
            isolated = XRaySession(domain)
            return isolated.compute_projections(
                number_samples=number_samples,
                requirement_space=requirement_space,
                rng=worker_rng,
                cancel_requested=cancel_requested,
                progress_callback=progress_callback,
            )

        return self._submit(
            XRayJobKind.PROJECTION_EVALUATION,
            _operation,
            work_plan.selected_pair_count,
            domain.resource_limits.maximum_wall_time_seconds,
        )

    def submit_optimization(
        self,
        session: XRaySession,
        *,
        options: BoxSsoOptions | None = None,
        rng: np.random.Generator | None = None,
    ) -> XRayJobHandle:
        """Queue box optimization with a copy of the domain configuration.

        Check the optimization work plan before submission. Create an isolated worker session and
        return its proposed result.
        Solution Space Optimization (SSO) does not update the live session until the caller commits
        that result.

        Parameters
        ----------
        session : XRaySession
            Live session whose domain configuration is copied for the worker.
        options : BoxSsoOptions | None
            Optional box Solution Space Optimization (SSO) options; domain configuration is used
            when omitted.
        rng : numpy.random.Generator | None
            Worker-owned random generator. A new generator is used when omitted.

        Returns
        -------
        XRayJobHandle
            Job identifier used for cancellation and completion waiting.

        Raises
        ------
        ValueError
            If the session's optimization work plan exceeds its configured limits.
        RuntimeError
            If the service is closed, another job is active, or a timed-out function still runs.

        Notes
        -----
        Cancellation discards the proposal after optimization returns. It cannot interrupt an
        arbitrary caller-supplied optimizer or model function. A supplied generator belongs to
        this worker until its function returns.
        """
        session.plan_optimization(options)
        domain = session.domain.snapshot()
        worker_rng = np.random.default_rng() if rng is None else rng

        def _operation(
            _cancel_requested: Callable[[], bool],
            progress_callback: Callable[[int, int], None],
        ) -> XRayJobResult:
            """Optimize an isolated runtime and return its proposed state."""
            isolated = XRaySession(domain)
            result = isolated.compute_optimization(options=options, rng=worker_rng)
            progress_callback(1, 1)
            return result

        return self._submit(
            XRayJobKind.OPTIMIZATION,
            _operation,
            1,
            domain.resource_limits.maximum_wall_time_seconds,
        )

    def cancel(self, handle: XRayJobHandle) -> bool:
        """Request cancellation of the identified job.

        The worker must observe this request at a cancellation check. This is cooperative
        cancellation.

        Parameters
        ----------
        handle : XRayJobHandle
            Job identifier returned when the job was submitted.

        Returns
        -------
        bool
            True when the job existed and had not already terminated.
        """
        with self._lock:
            state = self._states.get(handle.identifier)
            if state is None or state.done.is_set() or state.handle != handle:
                return False
            state.cancel_requested.set()
            return True

    def wait(self, handle: XRayJobHandle, timeout: float | None = None) -> bool:
        """Wait until one job has emitted its terminal event.

        Parameters
        ----------
        handle : XRayJobHandle
            Job identifier returned when the job was submitted.
        timeout : float | None
            Maximum seconds to wait, or ``None`` for no timeout.

        Returns
        -------
        bool
            True if the job terminated before the timeout.

        Raises
        ------
        KeyError
            If the handle is unknown or its completed state is no longer retained.

        Notes
        -----
        Wait on the terminal-event signal. A deadline can set that signal while the worker still
        runs; use wait_for_worker when actual function completion matters.
        """
        with self._lock:
            state = self._states.get(handle.identifier)
            if state is None or state.handle != handle:
                raise KeyError("unknown X-Ray job handle")
        return state.done.wait(timeout)

    def wait_for_worker(self, handle: XRayJobHandle, timeout: float | None = None) -> bool:
        """Wait until the worker function has returned.

        Return false if the wait times out. A supervisory deadline can complete the job before this
        function-completion event occurs.
        The separate event distinguishes discarded results from configured functions that have
        actually
        stopped.

        Parameters
        ----------
        handle : XRayJobHandle
            Retained job identifier returned by this service.
        timeout : float | None
            Maximum seconds to wait, or None for no timeout.

        Returns
        -------
        bool
            True when the worker has returned; false when the wait expires first.

        Raises
        ------
        KeyError
            If the handle is unknown or its completed state is no longer retained.
        """
        with self._lock:
            state = self._states.get(handle.identifier)
            if state is None or state.handle != handle:
                raise KeyError("unknown X-Ray job handle")
        return state.worker_finished.wait(timeout)

    def wait_for_cancellation(
        self,
        handle: XRayJobHandle,
        timeout: float | None = None,
    ) -> bool:
        """Wait until cancellation has been requested for a submitted job.

        Parameters
        ----------
        handle : XRayJobHandle
            Retained job identifier returned by this service.
        timeout : float | None
            Maximum seconds to wait, or None for no timeout.

        Returns
        -------
        bool
            True when the request flag is set; false when the wait expires first.

        Raises
        ------
        KeyError
            If the handle is unknown or its completed state is no longer retained.

        Notes
        -----
        The request flag records intent. It does not prove that the worker observed cancellation
        or stopped. Ordinary successful completion does not set this flag.
        """
        with self._lock:
            state = self._states.get(handle.identifier)
            if state is None or state.handle != handle:
                raise KeyError("unknown X-Ray job handle")
        return state.cancel_requested.wait(timeout)

    def is_running(self, handle: XRayJobHandle | None = None) -> bool:
        """Return whether the service or selected job identifier is still running.

        Parameters
        ----------
        handle : XRayJobHandle | None
            Specific job identifier to inspect; ``None`` inspects the active slot.

        Returns
        -------
        bool
            True when the selected job has not terminated.

        Notes
        -----
        Unknown handles return false. A timed-out job has terminated as a job even if its worker
        function still runs. Inspect worker_diagnostics for that remaining resource ownership.
        """
        with self._lock:
            if handle is None:
                return self._active is not None
            state = self._states.get(handle.identifier)
            return state is not None and state.handle == handle and not state.done.is_set()

    def worker_diagnostics(self) -> XRayWorkerDiagnostics:
        """Report worker functions that remain active after cancellation, timeout, or window close.

        Returns
        -------
        XRayWorkerDiagnostics
            Shutdown status and retained handles whose worker-completion signal remains unset.

        Notes
        -----
        Inspect completion signals under the service lock. These signals track actual function
        return independently of supervisory job events, which can occur at a deadline.
        """
        with self._lock:
            residual = tuple(
                state.handle
                for state in self._states.values()
                if not state.worker_finished.is_set()
            )
            timed_out = tuple(
                state.handle
                for state in self._states.values()
                if state.timed_out and not state.worker_finished.is_set()
            )
            return XRayWorkerDiagnostics(self._closed, residual, timed_out, bool(residual))

    def poll_events(self) -> tuple[XRayJobEvent, ...]:
        """Drain all currently available worker messages without blocking.

        Returns
        -------
        tuple[XRayJobEvent, ...]
            Progress and terminal events in queue order.

        Notes
        -----
        Remove queued messages until the queue is empty. This transfers records without waiting
        for ongoing work and never commits them into the submitted live session.
        """
        events: list[XRayJobEvent] = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except Empty:
                return tuple(events)

    def shutdown(self, *, wait: bool | None = None) -> None:
        """Request cancellation, reject future submissions, and optionally wait for the worker.

        By default, wait for ordinary jobs to return. Do not wait for a configured function that has
        already
        exceeded its deadline.
        A Python thread cannot be forcibly terminated. Pass ``wait`` to override the default waiting
        rule.

        Parameters
        ----------
        wait : bool | None
            Choose whether to wait for the worker to finish. ``None`` joins ordinary
            work but does not wait forever for a configured function that already exceeded
            its job deadline.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            states = tuple(self._states.values())
        for state in states:
            if not state.done.is_set():
                state.cancel_requested.set()
        should_wait = (
            not any(state.timed_out and not state.worker_finished.is_set() for state in states)
            if wait is None
            else wait
        )
        self._executor.shutdown(wait=should_wait, cancel_futures=True)

    def _submit(
        self,
        kind: XRayJobKind,
        operation: _JobOperation,
        total_work: int,
        timeout_seconds: float,
    ) -> XRayJobHandle:
        """Reserve the worker slot and queue one operation.

        Reject submissions after shutdown, during an active job, or while a timed-out configured
        function
        continues.
        Start the deadline timer only if the operation has not already completed.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("X-Ray job service is shut down")
            if self._active is not None:
                raise RuntimeError("an X-Ray background job is already running")
            if any(
                state.timed_out and not state.worker_finished.is_set()
                for state in self._states.values()
            ):
                raise RuntimeError(
                    "a timed-out X-Ray callback is still running in the worker; "
                    "new work is rejected until it returns"
                )
            completed = [
                identifier
                for identifier, previous in self._states.items()
                if previous.worker_finished.is_set()
            ]
            for identifier in completed[:-64]:
                del self._states[identifier]
            handle = XRayJobHandle(self._next_identifier, kind)
            self._next_identifier += 1
            state = _JobState(
                handle,
                Event(),
                Event(),
                timeout_seconds,
            )
            timeout_timer = self._timer_factory(timeout_seconds, self._expire, (state,))
            timeout_timer.daemon = True
            state.timeout_timer = timeout_timer
            self._states[handle.identifier] = state
            self._active = state
        try:
            self._executor.submit(self._run, state, operation, total_work)
        except Exception:
            with self._lock:
                self._states.pop(handle.identifier, None)
                self._active = None
            raise
        with self._lock:
            if not state.terminal_published:
                assert state.timeout_timer is not None
                state.timeout_timer.start()
        return handle

    def _expire(self, state: _JobState) -> None:
        """Request cancellation and publish a timeout event.

        The terminal-event guard prevents a later configured function result from becoming a second
        completion
        event.
        """
        state.cancel_requested.set()
        self._publish_terminal(
            state,
            XRayJobTimedOut(state.handle, state.timeout_seconds),
            timed_out=True,
        )

    def _publish_terminal(
        self,
        state: _JobState,
        terminal: XRayJobEvent,
        *,
        timed_out: bool = False,
    ) -> None:
        """Publish at most one completion event under the service lock.

        Cancel the timer, release the active job slot, queue the event, and set the job-completion
        signal.
        The lock allows only one thread at a time to publish this final event.
        """
        with self._lock:
            if state.terminal_published:
                return
            state.terminal_published = True
            state.timed_out = timed_out
            if state.timeout_timer is not None:
                state.timeout_timer.cancel()
            if self._active is state:
                self._active = None
            self._events.put(terminal)
            state.done.set()

    def _run(self, state: _JobState, operation: _JobOperation, total_work: int) -> None:
        """Run one operation and report success, failure, or cancellation.

        Keep configured function completion separate from the reported job event.
        If cancellation was requested, discard returned values and configured function errors in
        favor of a
        cancellation event.
        """
        handle = state.handle
        with self._lock:
            if state.terminal_published:
                state.worker_finished.set()
                return

        def _progress(completed: int, total: int) -> None:
            """Queue progress unless cancellation or a completion event has already occurred.

            Read the job signals before adding the read-only progress record to the queue.
            """
            if not state.cancel_requested.is_set() and not state.terminal_published:
                self._events.put(XRayJobProgress(handle, completed, total))

        try:
            self._events.put(XRayJobProgress(handle, 0, total_work))
            try:
                result = operation(state.cancel_requested.is_set, _progress)
                terminal: XRayJobEvent = (
                    XRayJobCancelled(handle)
                    if state.cancel_requested.is_set()
                    else XRayJobCompleted(handle, result)
                )
            except XRayEvaluationCancelledError:
                terminal = XRayJobCancelled(handle)
            except Exception as error:
                terminal = (
                    XRayJobCancelled(handle)
                    if state.cancel_requested.is_set()
                    else XRayJobFailed(handle, error)
                )
            self._publish_terminal(state, terminal)
        finally:
            state.worker_finished.set()
