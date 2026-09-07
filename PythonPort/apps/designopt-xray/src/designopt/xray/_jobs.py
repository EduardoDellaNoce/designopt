"""Typed background execution service for Box X-Ray application jobs.

The service owns worker-thread lifetime and communicates exclusively through
immutable queue messages. It evaluates against snapshot sessions so submitted
work cannot expose partial results through the controller's live session.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from enum import Enum
from queue import Empty, SimpleQueue
from threading import Event, Lock, Timer

import numpy as np

from designopt.sso.models import (
    Box,
    BoxOptimizationResult,
    BoxSsoOptions,
    RequirementSpace,
)
from designopt.sso.plotting import ProjectionEvaluation
from designopt.sso.xray import (
    XRayEvaluationCancelledError,
    XRayOptimizationWorkPlan,
    XRaySession,
    XRayWorkPlan,
)


class XRayJobKind(Enum):
    """Kinds of model work supported by :class:`XRayJobService`."""

    PROJECTION_EVALUATION = "projection-evaluation"
    OPTIMIZATION = "optimization"


@dataclass(frozen=True, slots=True)
class XRayJobHandle:
    """Stable identifier returned for one submitted background job.

    Attributes
    ----------
    identifier : int
        Monotonically increasing service-local job identifier.
    kind : XRayJobKind
        Operation represented by the handle.
    """

    identifier: int
    kind: XRayJobKind


@dataclass(frozen=True, slots=True)
class XRayProjectionJobResult:
    """Projection data produced against an isolated session snapshot.

    Attributes
    ----------
    projections : tuple[ProjectionEvaluation, ...]
        Completed projections in configured pair order.
    evaluation_data : tuple[object, ...]
        Evaluation records aligned with ``projections``.
    work_plan : XRayWorkPlan
        Validated estimate that preceded every allocation in this result.
    """

    projections: tuple[ProjectionEvaluation, ...]
    evaluation_data: tuple[object, ...]
    work_plan: XRayWorkPlan


@dataclass(frozen=True, slots=True)
class XRayOptimizationJobResult:
    """Optimization result and proposed solution box from a snapshot session.

    Attributes
    ----------
    optimization : BoxOptimizationResult
        Completed box-SSO result.
    solution_box : Box
        Candidate box proposed by the completed optimization.
    work_plan : XRayOptimizationWorkPlan
        Validated estimate that preceded optimizer submission.
    """

    optimization: BoxOptimizationResult
    solution_box: Box
    work_plan: XRayOptimizationWorkPlan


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
    """

    handle: XRayJobHandle
    completed: int
    total: int


@dataclass(frozen=True, slots=True)
class XRayJobCompleted:
    """Terminal success message carrying an isolated result.

    Attributes
    ----------
    handle : XRayJobHandle
        Job that completed successfully.
    result : XRayJobResult
        Typed operation result ready for controller-thread application.
    """

    handle: XRayJobHandle
    result: XRayJobResult


@dataclass(frozen=True, slots=True)
class XRayJobFailed:
    """Terminal failure message carrying the worker exception.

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
    """Terminal message for a cooperatively cancelled or discarded job.

    Attributes
    ----------
    handle : XRayJobHandle
        Job whose cancellation request was observed.
    """

    handle: XRayJobHandle


@dataclass(frozen=True, slots=True)
class XRayJobTimedOut:
    """Terminal deadline event whose eventual worker result is discarded.

    The service cannot forcibly terminate arbitrary Python evaluator code in a
    thread. It therefore enforces the deadline at the ownership boundary:
    cancellation is requested, the live controller is released, and any late
    isolated result is permanently discarded.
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
    """Synchronization state owned by one submitted job."""

    handle: XRayJobHandle
    cancel_requested: Event
    done: Event
    timeout_seconds: float
    worker_finished: Event = field(default_factory=Event)
    timeout_timer: Timer | None = None
    terminal_published: bool = False
    timed_out: bool = False


class XRayJobService:
    """Execute at most one isolated X-Ray model job on a worker thread.

    The service never mutates the submitted live session. Callers drain typed
    events and decide on their owning thread whether a completed result should
    become visible. Projection evaluation supports cooperative cancellation at
    pair boundaries. A running optimizer cannot be interrupted internally, so
    cancellation discards its isolated result when the optimizer returns.
    """

    def __init__(
        self,
        *,
        timer_factory: Callable[..., Timer] = Timer,
    ) -> None:
        """Create an idle service with an injectable deadline scheduler."""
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
        """Submit projection evaluation against a domain snapshot.

        Parameters
        ----------
        session : XRaySession
            Live session whose domain configuration is snapshotted. Its result
            fields are never mutated by the worker.
        number_samples : int | None
            Optional samples per projection; ``None`` uses domain policy.
        requirement_space : RequirementSpace
            Requirement-label combination policy.
        rng : numpy.random.Generator | None
            Worker-owned random generator. A new generator is used when omitted.

        Returns
        -------
        XRayJobHandle
            Handle used for cancellation and completion waiting.
        """
        work_plan = session.plan_projection_evaluation(number_samples)
        domain = replace(session.domain)
        worker_rng = np.random.default_rng() if rng is None else rng

        def _operation(
            cancel_requested: Callable[[], bool],
            progress_callback: Callable[[int, int], None],
        ) -> XRayJobResult:
            """Evaluate projections on an isolated runtime."""
            isolated = XRaySession(domain)
            projections = isolated.evaluate_projections(
                number_samples=number_samples,
                requirement_space=requirement_space,
                rng=worker_rng,
                cancel_requested=cancel_requested,
                progress_callback=progress_callback,
            )
            assert isolated.last_work_plan is not None
            return XRayProjectionJobResult(
                projections,
                isolated.evaluation_data,
                isolated.last_work_plan,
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
        """Submit box optimization against a domain snapshot.

        Parameters
        ----------
        session : XRaySession
            Live session whose domain configuration is snapshotted.
        options : BoxSsoOptions | None
            Optional box-SSO options; domain configuration is used when omitted.
        rng : numpy.random.Generator | None
            Worker-owned random generator. A new generator is used when omitted.

        Returns
        -------
        XRayJobHandle
            Handle used for cancellation and completion waiting.
        """
        work_plan = session.plan_optimization(options)
        domain = replace(session.domain)
        worker_rng = np.random.default_rng() if rng is None else rng

        def _operation(
            _cancel_requested: Callable[[], bool],
            progress_callback: Callable[[int, int], None],
        ) -> XRayJobResult:
            """Optimize an isolated runtime and return its proposed state."""
            isolated = XRaySession(domain)
            optimization = isolated.optimize(options=options, rng=worker_rng)
            progress_callback(1, 1)
            assert isolated.last_optimization_work_plan == work_plan
            return XRayOptimizationJobResult(
                optimization,
                domain.solution_box,
                work_plan,
            )

        return self._submit(
            XRayJobKind.OPTIMIZATION,
            _operation,
            1,
            domain.resource_limits.maximum_wall_time_seconds,
        )

    def cancel(self, handle: XRayJobHandle) -> bool:
        """Request cancellation of the identified job.

        Parameters
        ----------
        handle : XRayJobHandle
            Handle returned when the job was submitted.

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
            Handle returned when the job was submitted.
        timeout : float | None
            Maximum seconds to wait, or ``None`` for no timeout.

        Returns
        -------
        bool
            True if the job terminated before the timeout.

        Raises
        ------
        KeyError
            If the handle was not submitted by this service.
        """
        with self._lock:
            state = self._states.get(handle.identifier)
            if state is None or state.handle != handle:
                raise KeyError("unknown X-Ray job handle")
        return state.done.wait(timeout)

    def wait_for_worker(self, handle: XRayJobHandle, timeout: float | None = None) -> bool:
        """Wait until the worker callback itself has returned.

        Unlike :meth:`wait`, this synchronization point remains false after a
        supervisory timeout until the isolated callback has actually stopped.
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
        """Wait until cancellation has been requested for a submitted job."""
        with self._lock:
            state = self._states.get(handle.identifier)
            if state is None or state.handle != handle:
                raise KeyError("unknown X-Ray job handle")
        return state.cancel_requested.wait(timeout)

    def is_running(self, handle: XRayJobHandle | None = None) -> bool:
        """Return whether the service or selected handle is still running.

        Parameters
        ----------
        handle : XRayJobHandle | None
            Specific handle to inspect; ``None`` inspects the active slot.

        Returns
        -------
        bool
            True when the selected job has not terminated.
        """
        with self._lock:
            if handle is None:
                return self._active is not None
            state = self._states.get(handle.identifier)
            return state is not None and state.handle == handle and not state.done.is_set()

    def poll_events(self) -> tuple[XRayJobEvent, ...]:
        """Drain all currently available worker messages without blocking.

        Returns
        -------
        tuple[XRayJobEvent, ...]
            Progress and terminal events in queue order.
        """
        events: list[XRayJobEvent] = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except Empty:
                return tuple(events)

    def shutdown(self, *, wait: bool | None = None) -> None:
        """Cancel work and reject future submissions.

        By default ordinary jobs are joined, preserving deterministic cleanup.
        A job that already exceeded its supervising deadline is not joined,
        because arbitrary third-party evaluator code cannot be killed safely
        inside a Python thread. Pass ``wait`` explicitly to override this
        selection.

        Parameters
        ----------
        wait : bool | None
            Explicitly join or do not join the worker. ``None`` joins ordinary
            work but does not wait forever for a callback that already exceeded
            its supervisory deadline.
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
        """Reserve the worker slot and submit one typed operation."""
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
        """Publish one deadline event and make every late result stale."""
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
        """Publish exactly one terminal event for a state under the service lock."""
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
        """Execute one operation and publish exactly one terminal event."""
        handle = state.handle
        with self._lock:
            if state.terminal_published:
                state.worker_finished.set()
                return

        def _progress(completed: int, total: int) -> None:
            """Publish validated worker progress unless cancellation won."""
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
