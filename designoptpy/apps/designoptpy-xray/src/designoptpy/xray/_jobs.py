# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run X-Ray model jobs and export writes on one background worker thread.

A thread runs code independently inside the same Python process. The worker computes
projections or an optimization while the controller keeps the window responsive. The worker
evaluates a copy of the domain in its own session, so the live session stays unchanged. The
worker also writes the files of a save from inputs that the controller prepared. The worker
sends read-only progress and completion messages through a queue. The controller reads them
and commits a completed result into the live session after validation.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Lock

import numpy as np

from designoptpy.core import RequirementSpace
from designoptpy.sso.models import BoxSsoOptions
from designoptpy.sso.xray import (
    XRayEvaluationCancelledError,
    XRayOptimizationResult,
    XRayProjectionResult,
    XRaySession,
)


class XRayJobKind(Enum):
    """Identify the operation of a job: projection evaluation, box optimization, or export."""

    PROJECTION_EVALUATION = "projection-evaluation"
    OPTIMIZATION = "optimization"
    EXPORT = "export"


@dataclass(frozen=True, slots=True)
class XRayJobHandle:
    """Identify one submitted job.

    Attributes
    ----------
    identifier : int
        Number that increases with each submission to one service.
    kind : XRayJobKind
        Operation of the job.
    """

    identifier: int
    kind: XRayJobKind


# An export job returns the folder that it published.
type XRayJobResult = XRayProjectionResult | XRayOptimizationResult | Path


@dataclass(frozen=True, slots=True)
class XRayJobProgress:
    """Report the completed work units of a running job.

    Attributes
    ----------
    handle : XRayJobHandle
        Job that reports progress.
    completed, total : int
        Completed and expected work units.

    Notes
    -----
    A projection job counts completed variable pairs. An optimization has one unit: zero
    before the optimizer runs and one after it returns. It reports no iterations. An export
    job counts written files.
    """

    handle: XRayJobHandle
    completed: int
    total: int


@dataclass(frozen=True, slots=True)
class XRayJobCompleted:
    """Carry the complete result of a successful job.

    Attributes
    ----------
    handle : XRayJobHandle
        Job that completed.
    result : XRayJobResult
        Result that the controller commits on its own thread. An export job gives the
        published folder.
    """

    handle: XRayJobHandle
    result: XRayJobResult


@dataclass(frozen=True, slots=True)
class XRayJobFailed:
    """Carry the exception that the evaluator or the optimizer raised.

    Attributes
    ----------
    handle : XRayJobHandle
        Job that failed.
    error : Exception
        Exception raised in the worker.
    """

    handle: XRayJobHandle
    error: Exception


@dataclass(frozen=True, slots=True)
class XRayJobCancelled:
    """Report that a job stopped after a cancellation request; its result is discarded.

    Attributes
    ----------
    handle : XRayJobHandle
        Job whose cancellation was requested.
    """

    handle: XRayJobHandle


@dataclass(frozen=True, slots=True)
class XRayJobTimedOut:
    """Report that a job reached its deadline; its result is discarded.

    A job stops at its next cancellation check after the deadline: a projection job between
    pairs and evaluation batches, an optimization job before its next evaluator batch.

    Attributes
    ----------
    handle : XRayJobHandle
        Job whose deadline passed.
    timeout_seconds : float
        Configured deadline in seconds, not a measured run time.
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
class _Job:
    """Track one submitted job: its deadline and two signals shared with the worker thread.

    A signal (``threading.Event``) is a flag that one thread sets and another thread reads
    or waits for. ``finished`` is set after the worker queued the final event.
    """

    handle: XRayJobHandle
    deadline: float
    timeout_seconds: float
    cancel_requested: Event = field(default_factory=Event)
    finished: Event = field(default_factory=Event)


class XRayJobService:
    """Run at most one X-Ray job, model work or an export, at a time on one worker thread.

    The service never changes the submitted session. The caller reads the queued events
    with ``poll_events`` and decides whether to commit a completed result.

    Notes
    -----
    Cancellation is cooperative: the worker stops at its next check. Projection evaluation
    checks between evaluation batches and between variable pairs. An optimization checks
    before each evaluator batch and after the optimizer returns. The domain limit
    ``maximum_wall_time_seconds`` is the job deadline; after it, the checks stop the job as
    a cancellation does. No check can interrupt evaluator code that is already running, or
    the trimming and final steps of one optimization iteration. A late result is then
    discarded.

    An export job has no deadline and ignores cancellation. It publishes its folder in its
    last step, and a later request could not undo the written files. Its final event
    therefore always states what happened: the published folder or the write error.
    """

    # Finished jobs whose handles stay valid for wait() and cancel().
    _RETAINED_FINISHED_JOBS = 64

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        """Create an idle service with one worker thread.

        Parameters
        ----------
        clock : callable, optional
            Monotonic time in seconds. Deadlines use it. Tests pass a controlled clock so
            that a deadline can pass without waiting.

        Returns
        -------
        None
            No return value.
        """
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="xray-job")
        self._events: SimpleQueue[XRayJobEvent] = SimpleQueue()
        self._clock = clock
        self._lock = Lock()
        self._jobs: dict[int, _Job] = {}
        self._active: _Job | None = None
        self._next_identifier = 1
        self._closed = False

    def submit_projection_evaluation(
        self,
        session: XRaySession,
        *,
        number_samples: int | None = None,
        requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
        rng: np.random.Generator | None = None,
        pairs: Sequence[tuple[int, int]] | None = None,
    ) -> XRayJobHandle:
        """Queue projection evaluation of a copy of the session domain.

        Parameters
        ----------
        session : XRaySession
            Live session. The worker copies its domain and never changes the session.
        number_samples : int | None, default=None
            Positive number of samples per projection; ``None`` uses the domain setting.
        requirement_space : RequirementSpace, default=RequirementSpace.OMEGA_2
            Rule that combines the requirement labels.
        rng : numpy.random.Generator | None, default=None
            Generator that the worker owns until the job finishes. ``None`` creates one.
        pairs : Sequence[tuple[int, int]] | None, default=None
            Ordered zero-based pairs to evaluate, such as every ordered pair of a matrix view.
            ``None`` evaluates ``desired_pairs``. The domain stays unchanged.

        Returns
        -------
        XRayJobHandle
            Handle for cancellation and waiting.

        Raises
        ------
        ValueError
            If the pairs times the samples per pair exceed 2,000,000 (the total-sample rule
            of :meth:`designoptpy.sso.xray.XRayDomain.plan_workload`). The check runs before
            the job is queued, so no worker starts.
        RuntimeError
            If the service is shut down or another job is running.

        Notes
        -----
        The copy isolates the configuration and the result arrays. An evaluator without
        ``clone_configuration`` stays shared, so its hidden state is the caller's concern.
        The worker session holds the retained ``projection_result`` of ``session``, an
        immutable record, so that ``reuse_unchanged_projections`` can copy its unchanged pairs.
        """
        work_plan = session.domain.plan_workload(number_samples, pairs)
        domain = session.domain.snapshot()
        retained = session.projection_result
        worker_rng = np.random.default_rng() if rng is None else rng

        def operation(
            stop_requested: Callable[[], bool],
            progress: Callable[[int, int], None],
        ) -> XRayJobResult:
            """Evaluate the projections in an isolated session and return the result.

            ``stop_requested`` is the cancellation check, and ``progress`` receives the
            completed and total variable pairs.

            Parameters
            ----------
            stop_requested : Callable[[], bool]
                No-argument cancellation/deadline predicate checked between evaluation batches and
                pairs.
            progress : Callable[[int, int], None]
                Callback receiving completed and total variable-pair counts.

            Returns
            -------
            XRayJobResult
                Isolated projection result. Cancellation propagates as XRayEvaluationCancelledError
                to the worker wrapper.
            """
            return XRaySession(domain, projection_result=retained).compute_projections(
                number_samples=number_samples,
                requirement_space=requirement_space,
                rng=worker_rng,
                cancel_requested=stop_requested,
                progress_callback=progress,
                pairs=work_plan.pairs,
            )

        return self._submit(
            XRayJobKind.PROJECTION_EVALUATION,
            operation,
            len(work_plan.pairs),
            domain.resource_limits.maximum_wall_time_seconds,
        )

    def submit_optimization(
        self,
        session: XRaySession,
        *,
        options: BoxSsoOptions | None = None,
        rng: np.random.Generator | None = None,
    ) -> XRayJobHandle:
        """Queue box optimization of a copy of the session domain.

        Parameters
        ----------
        session : XRaySession
            Live session. The worker copies its domain and never changes the session.
        options : BoxSsoOptions | None, default=None
            Optimization options; ``None`` uses the domain options.
        rng : numpy.random.Generator | None, default=None
            Generator that the worker owns until the job finishes. ``None`` creates one.

        Returns
        -------
        XRayJobHandle
            Handle for cancellation and waiting.

        Raises
        ------
        ValueError
            If the optimization work plan exceeds the domain limits.
        RuntimeError
            If the service is shut down or another job is running.

        Notes
        -----
        A cancellation or a passed deadline stops the optimizer before its next evaluator
        batch. A request during the trimming or the final steps of one iteration takes effect
        at the next batch or when the optimizer returns. The job then ends without a result.
        """
        session.plan_optimization(options)
        domain = session.domain.snapshot()
        worker_rng = np.random.default_rng() if rng is None else rng

        def operation(
            stop_requested: Callable[[], bool],
            progress: Callable[[int, int], None],
        ) -> XRayJobResult:
            """Optimize the box in an isolated session, report one completed unit, and return.

            Parameters
            ----------
            stop_requested : Callable[[], bool]
                No-argument cancellation/deadline predicate checked before each evaluator batch
                of the optimizer and after it returns.
            progress : Callable[[int, int], None]
                Callback receiving (1, 1) after optimization completes.

            Returns
            -------
            XRayJobResult
                Isolated optimization proposal. Cancellation propagates as
                XRayEvaluationCancelledError to the worker wrapper.
            """
            result = XRaySession(domain).compute_optimization(
                options=options, rng=worker_rng, cancel_requested=stop_requested
            )
            progress(1, 1)
            return result

        return self._submit(
            XRayJobKind.OPTIMIZATION,
            operation,
            1,
            domain.resource_limits.maximum_wall_time_seconds,
        )

    def submit_export(
        self,
        write: Callable[[Callable[[int, int], None]], Path],
        total_files: int,
    ) -> XRayJobHandle:
        """Queue the file writes of a prepared export.

        Parameters
        ----------
        write : Callable[[Callable[[int, int], None]], Path]
            Function that the worker calls as ``write(progress)``. It writes every file of
            one export and returns the published folder. ``progress`` receives the written
            and total file counts. The function must read only inputs that no other thread
            changes, such as rendered pixels and a copy of the session.
        total_files : int
            Nonnegative number of files, reported in the first progress event.

        Returns
        -------
        XRayJobHandle
            Handle for waiting. :meth:`cancel` does not stop an export.

        Raises
        ------
        RuntimeError
            If the service is shut down or another job is running.

        Notes
        -----
        The job has no deadline and ignores cancellation; see the class notes. A write error
        arrives as :class:`XRayJobFailed`.
        """

        def operation(
            stop_requested: Callable[[], bool],
            progress: Callable[[int, int], None],
        ) -> XRayJobResult:
            """Write the export files and return the published folder.

            Parameters
            ----------
            stop_requested : Callable[[], bool]
                Cancellation predicate of the worker. An export does not read it.
            progress : Callable[[int, int], None]
                Callback receiving written and total file counts.

            Returns
            -------
            XRayJobResult
                Published export folder.
            """
            return write(progress)

        return self._submit(XRayJobKind.EXPORT, operation, total_files, math.inf)

    def cancel(self, handle: XRayJobHandle) -> bool:
        """Request cancellation of a job; return True when the job had not finished.

        Parameters
        ----------
        handle : XRayJobHandle
            Handle returned by a ``submit_*`` method.

        Returns
        -------
        bool
            True when the request reached an unfinished job. False when the job has finished,
            is an export, or the handle is unknown or no longer retained.

        Notes
        -----
        Cancellation is cooperative: the worker observes the request at its next check (see
        the class notes). An export ignores cancellation, so no request is recorded for it.
        """
        with self._lock:
            job = self._jobs.get(handle.identifier)
            if (
                job is None
                or job.handle != handle
                or job.finished.is_set()
                or handle.kind is XRayJobKind.EXPORT
            ):
                return False
            job.cancel_requested.set()
            return True

    def wait(self, handle: XRayJobHandle, timeout: float | None = None) -> bool:
        """Wait until the job has queued its final event; return False after ``timeout``.

        Parameters
        ----------
        handle : XRayJobHandle
            Handle of a retained job.
        timeout : float | None, default=None
            Nonnegative longest wait in seconds. ``None`` waits without a limit.

        Returns
        -------
        bool
            True when the final event is queued; False when ``timeout`` passed first.

        Raises
        ------
        KeyError
            If the handle is unknown or no longer retained.
        """
        return self._job(handle).finished.wait(timeout)

    def wait_for_cancellation(
        self,
        handle: XRayJobHandle,
        timeout: float | None = None,
    ) -> bool:
        """Wait until cancellation of the job was requested; return False after ``timeout``.

        A request records intent; it does not prove that the worker stopped. A normal
        completion does not set the request.

        Parameters
        ----------
        handle : XRayJobHandle
            Handle of a retained job.
        timeout : float | None, default=None
            Nonnegative longest wait in seconds. ``None`` waits without a limit.

        Returns
        -------
        bool
            True when cancellation was requested; False when ``timeout`` passed first.

        Raises
        ------
        KeyError
            If the handle is unknown or no longer retained.
        """
        return self._job(handle).cancel_requested.wait(timeout)

    def is_running(self, handle: XRayJobHandle | None = None) -> bool:
        """Return whether the job, or with ``None`` any job, has not finished.

        Parameters
        ----------
        handle : XRayJobHandle | None, default=None
            Job to check. ``None`` checks the active job of the service.

        Returns
        -------
        bool
            True while the job has not queued its final event. An unknown or no longer
            retained handle gives False.
        """
        with self._lock:
            job = self._active if handle is None else self._jobs.get(handle.identifier)
            return (
                job is not None
                and (handle is None or job.handle == handle)
                and not job.finished.is_set()
            )

    def runs_model(self) -> bool:
        """Return whether the active job can still call the model of its session.

        No explicit inputs.

        Returns
        -------
        bool
            True while a projection or optimization job has not finished. An export job
            writes files from rendered pixels and a copy of the session and calls no model,
            so it gives False.
        """
        with self._lock:
            job = self._active
            return (
                job is not None
                and job.handle.kind is not XRayJobKind.EXPORT
                and not job.finished.is_set()
            )

    def poll_events(self) -> tuple[XRayJobEvent, ...]:
        """Return all queued events in queue order without waiting for running work.

        No explicit inputs.

        Returns
        -------
        tuple[XRayJobEvent, ...]
            Events queued since the previous call, oldest first. The tuple is empty when no
            event is queued. Each returned event leaves the queue.
        """
        events: list[XRayJobEvent] = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except Empty:
                return tuple(events)

    def shutdown(self, *, wait: bool | None = None) -> None:
        """Cancel the running job, reject later submissions, and release the worker.

        Parameters
        ----------
        wait : bool | None
            True waits until the worker returns. False returns at once. ``None`` waits
            until the worker returns or the job deadline passes, whichever comes first. An
            export has no deadline, so ``None`` waits until its files are written.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Python cannot stop a thread from outside. A model function that never returns keeps
        its thread, and process exit waits for it.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            active = self._active
        if active is not None:
            active.cancel_requested.set()
        if wait is None:
            if active is not None:
                remaining = active.deadline - self._clock()
                active.finished.wait(None if math.isinf(remaining) else max(0.0, remaining))
            wait = False
        self._executor.shutdown(wait=wait, cancel_futures=True)

    def _job(self, handle: XRayJobHandle) -> _Job:
        """Return the retained job of a handle, or raise KeyError.

        Parameters
        ----------
        handle : XRayJobHandle
            Retained job handle. Its identifier and complete handle record must match.

        Returns
        -------
        _Job
            Service-owned mutable job record. An unknown or expired handle raises KeyError.
        """
        with self._lock:
            job = self._jobs.get(handle.identifier)
        if job is None or job.handle != handle:
            raise KeyError("unknown X-Ray job handle")
        return job

    def _submit(
        self,
        kind: XRayJobKind,
        operation: _JobOperation,
        total_work: int,
        timeout_seconds: float,
    ) -> XRayJobHandle:
        """Reserve the worker, record the deadline, and queue one operation.

        Parameters
        ----------
        kind : XRayJobKind
            Operation recorded in the handle.
        operation : callable
            Work called on the worker as ``operation(stop_requested, progress)``. It returns
            the job result.
        total_work : int
            Nonnegative number of work units reported in the first progress event.
        timeout_seconds : float
            Positive time from submission to the job deadline, in seconds of the service
            clock. Infinity sets no deadline.

        Returns
        -------
        XRayJobHandle
            Handle of the new job.

        Raises
        ------
        RuntimeError
            If the service is shut down or another job is running. An executor error also
            propagates after the reservation is released.

        Notes
        -----
        Keep only the most recent finished jobs, so that a long session does not accumulate
        records. Handles of older finished jobs become unknown to ``wait`` and ``cancel``.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("X-Ray job service is shut down")
            if self._active is not None:
                raise RuntimeError("an X-Ray background job is already running")
            finished = [key for key, job in self._jobs.items() if job.finished.is_set()]
            for key in finished[: -self._RETAINED_FINISHED_JOBS]:
                del self._jobs[key]
            handle = XRayJobHandle(self._next_identifier, kind)
            self._next_identifier += 1
            job = _Job(handle, self._clock() + timeout_seconds, timeout_seconds)
            self._jobs[handle.identifier] = job
            self._active = job
        try:
            self._executor.submit(self._run, job, operation, total_work)
        except Exception:
            with self._lock:
                self._jobs.pop(handle.identifier, None)
                self._active = None
            raise
        return handle

    def _run(self, job: _Job, operation: _JobOperation, total_work: int) -> None:
        """Run one operation on the worker and queue exactly one final event.

        Parameters
        ----------
        job : _Job
            Submitted job whose deadline and signals the operation checks.
        operation : callable
            Work called as ``operation(stop_requested, progress)``.
        total_work : int
            Number of work units reported in the first progress event.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The operation stops at its checks once cancellation is requested or the deadline
        has passed; projection evaluation then raises XRayEvaluationCancelledError. The final
        event follows this precedence: a cancellation request, then a passed deadline, then
        an exception, then the completed result. A cancellation or a deadline therefore
        discards a result or an error that arrives afterwards. An export skips the first two
        steps, because its files exist once it returns; see the class notes.
        """

        def stop_requested() -> bool:
            """Return True after a cancellation request or once the clock reaches the deadline.

            No inputs.

            Returns
            -------
            bool
                True after cancellation or at/after the enclosing job deadline; False while work is
                still wanted.
            """
            return job.cancel_requested.is_set() or self._clock() >= job.deadline

        def progress(completed: int, total: int) -> None:
            """Queue ``completed`` of ``total`` work units while the job is still wanted.

            Parameters
            ----------
            completed : int
                Nonnegative completed-work count supplied by the operation.
            total : int
                Nonnegative total-work count in the same units as completed.

            Returns
            -------
            None
                No return value.
            """
            if not stop_requested():
                self._events.put(XRayJobProgress(job.handle, completed, total))

        outcome: XRayJobResult | Exception | None = None
        try:
            self._events.put(XRayJobProgress(job.handle, 0, total_work))
            outcome = operation(stop_requested, progress)
        except XRayEvaluationCancelledError:
            outcome = None
        except Exception as error:
            outcome = error
        finally:
            final: XRayJobEvent
            stoppable = job.handle.kind is not XRayJobKind.EXPORT
            if stoppable and job.cancel_requested.is_set():
                final = XRayJobCancelled(job.handle)
            elif stoppable and self._clock() >= job.deadline:
                final = XRayJobTimedOut(job.handle, job.timeout_seconds)
            elif outcome is None:
                final = XRayJobCancelled(job.handle)
            elif isinstance(outcome, Exception):
                final = XRayJobFailed(job.handle, outcome)
            else:
                final = XRayJobCompleted(job.handle, outcome)
            # Queue the event and release the worker under the lock. A controller that
            # reads the event and submits the next job then finds the worker free.
            with self._lock:
                self._events.put(final)
                job.finished.set()
                if self._active is job:
                    self._active = None
