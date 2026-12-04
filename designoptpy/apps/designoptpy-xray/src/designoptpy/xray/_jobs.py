# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run X-Ray model jobs and export writes on one background worker thread.

A thread runs code independently inside the same Python process. The worker computes
projections or an optimization while the controller keeps the window responsive.

Isolation. A model job evaluates a snapshot of the domain in its own session, so the live
session stays unchanged while the job runs. An export job writes files from inputs that the
controller prepared and that no other thread changes. The worker sends read-only progress and
completion events through a queue. The controller reads them on its own thread and decides
whether to commit a completed result into the live session.

Cancellation is cooperative: a request sets a signal, and the worker stops at its next check.
A signal (``threading.Event``) is a flag that one thread sets and another thread reads or waits
for. Projection evaluation checks between evaluation batches and between variable pairs. An
optimization checks before each evaluator batch and after the optimizer returns. The domain
limit ``maximum_wall_time_seconds`` sets the job deadline; after it, the checks stop the job
as a cancellation does. No check can interrupt evaluator code that is already running, or the
trimming and final steps of one optimization iteration. A result that arrives after a
cancellation or a deadline is discarded.

An export job has no deadline and ignores cancellation. It publishes its folder in its last
step, and a later request could not undo the written files. Its final event therefore always
states what happened: the published folder or the write error.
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
    """Operation of a job: projection evaluation, box optimization, or export."""

    PROJECTION_EVALUATION = "projection-evaluation"
    OPTIMIZATION = "optimization"
    EXPORT = "export"


@dataclass(frozen=True, slots=True)
class XRayJobHandle:
    """Identifier of one submitted job.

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
    """Completed work units of a running job.

    A projection job counts completed variable pairs. An optimization has one unit: 0 before the
    optimizer runs and 1 after it returns; it reports no iterations. An export job counts written
    files.

    Attributes
    ----------
    handle : XRayJobHandle
        Job that reports progress.
    completed, total : int
        Completed and expected work units.
    """

    handle: XRayJobHandle
    completed: int
    total: int


@dataclass(frozen=True, slots=True)
class XRayJobCompleted:
    """Final event of a successful job.

    Attributes
    ----------
    handle : XRayJobHandle
        Job that completed.
    result : XRayJobResult
        Result that the controller can commit on its own thread. An export job gives the
        published folder.
    """

    handle: XRayJobHandle
    result: XRayJobResult


@dataclass(frozen=True, slots=True)
class XRayJobFailed:
    """Final event of a job whose operation raised an exception.

    Attributes
    ----------
    handle : XRayJobHandle
        Job that failed.
    error : Exception
        Exception of the evaluator, the optimizer, or the export writer.
    """

    handle: XRayJobHandle
    error: Exception


@dataclass(frozen=True, slots=True)
class XRayJobCancelled:
    """Final event of a job that stopped after a cancellation request; its result is discarded.

    Attributes
    ----------
    handle : XRayJobHandle
        Job whose cancellation was requested.
    """

    handle: XRayJobHandle


@dataclass(frozen=True, slots=True)
class XRayJobTimedOut:
    """Final event of a job that reached its deadline; its result is discarded.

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
    """One submitted job: its deadline and the signals that it shares with the worker thread.

    ``finished`` is set after the worker queued the final event.
    """

    handle: XRayJobHandle
    deadline: float
    timeout_seconds: float
    cancel_requested: Event = field(default_factory=Event)
    finished: Event = field(default_factory=Event)


class XRayJobService:
    """Run at most one X-Ray job, model work or an export, at a time on one worker thread.

    The service never changes a submitted session. The caller reads the events with
    :meth:`poll_events` and decides whether to commit a completed result. The module docstring
    explains cancellation, deadlines, and the export rules.
    """

    # Finished jobs whose handles stay valid for wait() and cancel().
    _RETAINED_FINISHED_JOBS = 64

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        """Create an idle service with one worker thread.

        Parameters
        ----------
        clock : Callable[[], float], default=time.monotonic
            Monotonic time in seconds, which the deadlines use. A test can pass a controlled clock,
            so that a deadline passes without waiting.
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
        """Queue projection evaluation of a snapshot of the session domain.

        The worker session also holds the ``projection_result`` of ``session``, an immutable record,
        so that ``reuse_unchanged_projections`` can copy its unchanged pairs. The snapshot isolates
        the configuration and the result arrays. An evaluator without ``clone_configuration`` stays
        shared, so the caller is responsible for its hidden state.

        Parameters
        ----------
        session : XRaySession
            Live session. The job does not change it.
        number_samples : int | None, default=None
            Positive number of samples per projection. None uses the domain setting.
        requirement_space : RequirementSpace, default=RequirementSpace.OMEGA_2
            Rule that combines the requirement labels.
        rng : numpy.random.Generator | None, default=None
            Generator that the worker owns until the job finishes. None creates one.
        pairs : Sequence[tuple[int, int]] | None, default=None
            Ordered zero-based pairs to evaluate, such as every ordered pair of a matrix view. None
            evaluates ``desired_pairs``. The domain stays unchanged.

        Returns
        -------
        XRayJobHandle
            Handle for cancellation and waiting.

        Raises
        ------
        ValueError
            If the request exceeds the total-sample limit of
            :meth:`designoptpy.sso.xray.XRayDomain.plan_workload`. No job is queued then.
        RuntimeError
            If the service is shut down or another job is running.
        """
        work_plan = session.domain.plan_workload(number_samples, pairs)
        domain = session.domain.snapshot()
        retained = session.projection_result
        worker_rng = np.random.default_rng() if rng is None else rng

        def operation(
            stop_requested: Callable[[], bool],
            progress: Callable[[int, int], None],
        ) -> XRayJobResult:
            """Evaluate the projections in the isolated session.

            ``stop_requested`` is checked between evaluation batches and pairs; a stop raises
            ``XRayEvaluationCancelledError``. ``progress`` receives completed and total pairs.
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
        """Queue box optimization of a snapshot of the session domain.

        Parameters
        ----------
        session : XRaySession
            Live session. The job does not change it.
        options : BoxSsoOptions | None, default=None
            Optimization options. None uses the domain options.
        rng : numpy.random.Generator | None, default=None
            Generator that the worker owns until the job finishes. None creates one.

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
        """
        session.plan_optimization(options)
        domain = session.domain.snapshot()
        worker_rng = np.random.default_rng() if rng is None else rng

        def operation(
            stop_requested: Callable[[], bool],
            progress: Callable[[int, int], None],
        ) -> XRayJobResult:
            """Optimize the box in the isolated session, then report one completed unit.

            ``stop_requested`` is checked before each evaluator batch and after the optimizer
            returns; a stop raises ``XRayEvaluationCancelledError``.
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

        The job has no deadline and ignores cancellation (see the module docstring). A write error
        arrives as :class:`XRayJobFailed`.

        Parameters
        ----------
        write : Callable[[Callable[[int, int], None]], Path]
            Function that the worker calls as ``write(progress)``. It writes every file of one
            export and returns the published folder. ``progress`` receives the written and total
            file counts. The function must read only inputs that no other thread changes, such as
            rendered pixels and a copy of the session.
        total_files : int
            Number of files, at least 0, reported in the first progress event.

        Returns
        -------
        XRayJobHandle
            Handle for waiting. :meth:`cancel` does not stop an export.

        Raises
        ------
        RuntimeError
            If the service is shut down or another job is running.
        """

        def operation(
            stop_requested: Callable[[], bool],
            progress: Callable[[int, int], None],
        ) -> XRayJobResult:
            """Write the export files and return the published folder."""
            return write(progress)

        return self._submit(XRayJobKind.EXPORT, operation, total_files, math.inf)

    def cancel(self, handle: XRayJobHandle) -> bool:
        """Request cancellation of a job.

        The worker stops at its next check (see the module docstring).

        Parameters
        ----------
        handle : XRayJobHandle
            Handle returned by a ``submit_*`` method.

        Returns
        -------
        bool
            True when the request reached an unfinished job. False when the job has finished, is an
            export, or the handle is unknown or no longer retained; no request is recorded then.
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
        """Wait until the job has queued its final event.

        Parameters
        ----------
        handle : XRayJobHandle
            Handle of a retained job.
        timeout : float | None, default=None
            Longest wait in seconds, at least 0. None waits without a limit.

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
        """Wait until cancellation of the job was requested.

        A request records intent; it does not prove that the worker stopped. A normal completion
        does not set the request.

        Parameters
        ----------
        handle : XRayJobHandle
            Handle of a retained job.
        timeout : float | None, default=None
            Longest wait in seconds, at least 0. None waits without a limit.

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
        """Return whether a job has not queued its final event.

        Parameters
        ----------
        handle : XRayJobHandle | None, default=None
            Job to check. None checks the active job of the service.

        Returns
        -------
        bool
            True while the job has not finished. An unknown or no longer retained handle gives
            False.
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

        Returns
        -------
        bool
            True while a projection or optimization job has not finished. An export job calls no
            model, so it gives False.
        """
        with self._lock:
            job = self._active
            return (
                job is not None
                and job.handle.kind is not XRayJobKind.EXPORT
                and not job.finished.is_set()
            )

    def poll_events(self) -> tuple[XRayJobEvent, ...]:
        """Remove and return the queued events, without waiting for running work.

        Returns
        -------
        tuple[XRayJobEvent, ...]
            Events queued since the previous call, oldest first. Empty when no event is queued.
        """
        events: list[XRayJobEvent] = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except Empty:
                return tuple(events)

    def shutdown(self, *, wait: bool | None = None) -> None:
        """Cancel the running job, reject later submissions, and release the worker.

        Python cannot stop a thread from outside. A model function that never returns keeps its
        thread, and process exit waits for it.

        Parameters
        ----------
        wait : bool | None, default=None
            True waits until the worker returns. False returns at once. None waits until the worker
            returns or the job deadline passes, whichever comes first. An export has no deadline, so
            None waits until its files are written.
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
        """Return the retained job of a handle.

        Parameters
        ----------
        handle : XRayJobHandle
            Handle whose identifier and complete record must match a retained job.

        Returns
        -------
        _Job
            Mutable job record of the service.

        Raises
        ------
        KeyError
            If the handle is unknown or no longer retained.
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

        Only the most recent finished jobs are kept, so a long session does not accumulate records.
        Older handles become unknown to :meth:`wait` and :meth:`cancel`.

        Parameters
        ----------
        kind : XRayJobKind
            Operation recorded in the handle.
        operation : _JobOperation
            Work called on the worker as ``operation(stop_requested, progress)``. It returns the job
            result.
        total_work : int
            Number of work units, at least 0, reported in the first progress event.
        timeout_seconds : float
            Positive time from submission to the deadline, in seconds of the service clock.
            Infinity sets no deadline.

        Returns
        -------
        XRayJobHandle
            Handle of the new job.

        Raises
        ------
        RuntimeError
            If the service is shut down or another job is running. An executor error also
            propagates, after the reservation is released.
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

        The final event follows this precedence: a cancellation request, then a passed deadline,
        then an exception, then the completed result. A cancellation or a deadline therefore
        discards a result or an error that arrives later. An export skips the first two steps,
        because its files exist once it returns.

        Parameters
        ----------
        job : _Job
            Submitted job whose deadline and signals the operation checks.
        operation : _JobOperation
            Work called as ``operation(stop_requested, progress)``.
        total_work : int
            Number of work units reported in the first progress event.
        """

        def stop_requested() -> bool:
            """Return True after a cancellation request or once the clock reaches the deadline."""
            return job.cancel_requested.is_set() or self._clock() >= job.deadline

        def progress(completed: int, total: int) -> None:
            """Queue a progress event while the job is still wanted."""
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
