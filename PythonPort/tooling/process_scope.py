"""Start qualification workers and remove their remaining owned processes.

Use Windows job objects or Portable Operating System Interface (POSIX) process groups to
own the lifetime of their member processes.

A Windows job object groups processes for termination and membership checks.
Retained native process handles provide a separate process-exit confirmation.
On POSIX systems, children normally inherit the worker's process group.
Ownership follows group membership, rather than descendant ancestry.
Cleanup assumes workers do not detach descendants into another group or session.
Detached descendants are outside these membership checks and termination signals.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from ctypes import wintypes
from pathlib import Path
from typing import Any, Protocol, TextIO, cast


class StageProcessOwner(Protocol):
    """Define how a stage starts, cleans, and terminates its process and child processes.

    A Python Protocol specifies required methods without requiring inheritance from a
    common implementation. Acceptance by matching method signatures is structural typing.
    An injected owner can therefore provide process control through its own implementation.
    """

    def start(
        self, command: tuple[str, ...], environment: dict[str, str], log_stream: TextIO, /
    ) -> subprocess.Popen[str]:
        """Start a worker and attach it to the owned process group or job."""

    def finish(self, process: subprocess.Popen[str], /) -> bool:
        """Clean the owned processes and return whether child processes survived the parent."""

    def terminate(self, process: subprocess.Popen[str], /) -> None:
        """Terminate all owned processes after a timeout or cancellation."""


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("per_process_time", ctypes.c_longlong),
        ("per_job_time", ctypes.c_longlong),
        ("flags", wintypes.DWORD),
        ("min_working_set", ctypes.c_size_t),
        ("max_working_set", ctypes.c_size_t),
        ("active_limit", wintypes.DWORD),
        ("affinity", ctypes.c_size_t),
        ("priority", wintypes.DWORD),
        ("scheduling", wintypes.DWORD),
    ]


class _Counters(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_ulonglong)
        for name in (
            "read_ops",
            "write_ops",
            "other_ops",
            "read_bytes",
            "write_bytes",
            "other_bytes",
        )
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("basic", _BasicLimits),
        ("io", _Counters),
        ("process_memory", ctypes.c_size_t),
        ("job_memory", ctypes.c_size_t),
        ("peak_process_memory", ctypes.c_size_t),
        ("peak_job_memory", ctypes.c_size_t),
    ]


class _Accounting(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_longlong)
        for name in ("user_time", "kernel_time", "period_user", "period_kernel")
    ] + [
        (name, wintypes.DWORD)
        for name in ("page_faults", "total_processes", "active_processes", "terminated_processes")
    ]


class ProcessScope:
    """Own the worker and its process-group or Windows job members for one qualification stage.

    Parameters
    ----------
    workspace : pathlib.Path
        Working directory for the stage.

    Notes
    -----
    If child processes remain after the parent succeeds, report the stage as abandoned
    work. On Windows, terminate the job and confirm empty accounting before closing it.
    Also wait for native exit of members captured before and immediately after termination.
    A member created between snapshots is covered by job termination and accounting,
    but has no retained handle guarantee. The snapshots are not an atomic membership freeze.
    The kill-on-close limit also terminates members if cleanup fails.
    If the worker cannot join that job, startup fails. On Portable Operating System
    Interface (POSIX) systems, start a new session and clean its process group.
    Clean the group even when the group leader has already exited.
    POSIX ownership follows process-group membership. Children normally inherit that group.
    Workers must not detach descendants into another group or session.
    These checks do not detect or terminate descendants that leave the owned group.
    """

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace
        self._job: Any = None
        self._kernel: Any = None

    def _create_job(self) -> None:
        """Create a Windows job that terminates member processes when its handle closes.

        Configure the native kill-on-close limit before assigning a worker.
        """
        kernel = cast(Any, ctypes).WinDLL("kernel32", use_last_error=True)
        for name, arguments, result in (
            ("CreateJobObjectW", [ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE),
            (
                "SetInformationJobObject",
                [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD],
                wintypes.BOOL,
            ),
            ("AssignProcessToJobObject", [wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
            ("TerminateJobObject", [wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
            ("OpenProcess", [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
            ("WaitForSingleObject", [wintypes.HANDLE, wintypes.DWORD], wintypes.DWORD),
            (
                "QueryInformationJobObject",
                [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p],
                wintypes.BOOL,
            ),
            ("CloseHandle", [wintypes.HANDLE], wintypes.BOOL),
        ):
            function = getattr(kernel, name)
            function.argtypes, function.restype = arguments, result
        job = kernel.CreateJobObjectW(None, None)
        if not job:
            raise cast(Any, ctypes).WinError(ctypes.get_last_error())
        self._kernel, self._job = kernel, job
        limits = _ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            error = cast(Any, ctypes).WinError(ctypes.get_last_error())
            kernel.CloseHandle(job)
            self._job = None
            raise error

    def start(
        self, command: tuple[str, ...], environment: dict[str, str], log_stream: TextIO, /
    ) -> subprocess.Popen[str]:
        """Start a worker in the owned process group or Windows job.

        On Windows, delay the real command until its bootstrap process joins the job.
        This
        ordering prevents child processes from starting before ownership is established.

        A bootstrap process performs startup setup before launching the requested
        command.
        Attaching it to the job first also contains child processes launched by the
        command.
        """
        if os.name == "nt":
            self._create_job()
        try:
            worker = command
            if os.name == "nt":
                # After the bootstrap joins the job, it can start the real command.
                # This order prevents workers from starting before job ownership.
                worker = (
                    sys.executable,
                    "-c",
                    (
                        "import subprocess,sys; "
                        "sys.stdin.buffer.read(1) or sys.exit(127); "
                        "sys.exit(subprocess.call(sys.argv[1:]))"
                    ),
                    *command,
                )
            process = subprocess.Popen(
                worker,
                cwd=self.workspace,
                env=environment,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                text=True,
                stdin=subprocess.PIPE if os.name == "nt" else None,
                start_new_session=os.name != "nt",
            )
            if os.name == "nt":
                handle = self._kernel.OpenProcess(0x0100 | 0x0001, False, process.pid)
                try:
                    if not handle or not self._kernel.AssignProcessToJobObject(self._job, handle):
                        process.kill()
                        process.wait(timeout=5)
                        raise cast(Any, ctypes).WinError(ctypes.get_last_error())
                finally:
                    if handle:
                        self._kernel.CloseHandle(handle)
                assert process.stdin is not None
                process.stdin.write("1")
                process.stdin.close()
            return process
        except BaseException:
            self._close_job()
            raise

    def _active_job_processes(self) -> int:
        """Return the number of processes still associated with the owned Windows job.

        Return zero when this scope has no job handle. Never query the caller's job.

        Native accounting tracks job membership, not process-handle exit signaling.
        A null job handle would instead query the calling process's job.
        """
        if self._job is None:
            return 0
        accounting = _Accounting()
        if not self._kernel.QueryInformationJobObject(
            self._job,
            1,
            ctypes.byref(accounting),
            ctypes.sizeof(accounting),
            None,
        ):
            raise cast(Any, ctypes).WinError(ctypes.get_last_error())
        return int(accounting.active_processes)

    def _job_member_handles(self, deadline: float) -> list[Any]:
        """Retain native handles for active Windows job members before termination.

        Grow the identifier buffer if processes join during the query.
        A retained handle refers to the same process even if its identifier is later reused.
        Skip a member only when Windows reports that it already ceased to exist.
        Close every retained handle if enumeration or opening a member fails.
        """
        capacity = max(1, self._active_job_processes())
        while True:

            class _ProcessIds(ctypes.Structure):
                _fields_ = [
                    ("assigned", wintypes.DWORD),
                    ("count", wintypes.DWORD),
                    ("identifiers", ctypes.c_size_t * capacity),
                ]

            members = _ProcessIds()
            if self._kernel.QueryInformationJobObject(
                self._job, 3, ctypes.byref(members), ctypes.sizeof(members), None
            ):
                break
            error = ctypes.get_last_error()
            if error != 234:  # ERROR_MORE_DATA
                raise cast(Any, ctypes).WinError(error)
            if time.monotonic() >= deadline:
                raise TimeoutError("Windows job member enumeration did not complete.")
            capacity = max(capacity * 2, int(members.assigned))
        handles: list[Any] = []
        try:
            for process_id in members.identifiers[: members.count]:
                handle = self._kernel.OpenProcess(0x00100000, False, process_id)  # SYNCHRONIZE
                if not handle:
                    error = ctypes.get_last_error()
                    if error == 87:  # ERROR_INVALID_PARAMETER: process already ceased to exist
                        continue
                    raise cast(Any, ctypes).WinError(error)
                handles.append(handle)
            return handles
        except BaseException:
            for handle in handles:
                self._kernel.CloseHandle(handle)
            raise

    def _close_job(self) -> None:
        """Terminate the Windows job and confirm retained member handles have exited.

        Allow at most five seconds for job accounting and native process exit confirmation.
        If termination or its exit check fails, still close the handle.

        Native termination requests can return before process exit completes.
        Retain member process handles before requesting termination.
        Job accounting can become empty before these handles signal process exit.
        Capture members again after termination to include late joins that remain associated.
        Confirm accounting and all retained handles before returning.
        A process created and removed between snapshots has no retained native exit check.
        The configured kill-on-close limit provides cleanup if the exit check fails.
        """
        if self._job is None:
            return
        handles: list[Any] = []
        try:
            deadline = time.monotonic() + 5.0
            handles = self._job_member_handles(deadline)
            if not self._kernel.TerminateJobObject(self._job, 1):
                raise cast(Any, ctypes).WinError(ctypes.get_last_error())
            handles.extend(self._job_member_handles(deadline))
            while self._active_job_processes():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Windows job member termination did not complete.")
                time.sleep(min(0.02, remaining))
            for handle in handles:
                milliseconds = max(0, int((deadline - time.monotonic()) * 1000))
                result = self._kernel.WaitForSingleObject(handle, milliseconds)
                if result == 0x00000102:  # WAIT_TIMEOUT
                    raise TimeoutError("Windows member process exit did not complete.")
                if result != 0:  # WAIT_OBJECT_0 confirms exit
                    raise cast(Any, ctypes).WinError(ctypes.get_last_error())
        finally:
            for handle in handles:
                self._kernel.CloseHandle(handle)
            self._kernel.CloseHandle(self._job)
            self._job = None

    def _group_exists(self, process_id: int) -> bool:
        """Return whether the process group exists after its leader exits.

        On Portable Operating System Interface (POSIX) systems, signal zero checks group
        existence without sending a termination signal.
        """
        try:
            cast(Callable[[int, int], None], vars(os)["killpg"])(process_id, 0)
            return True
        except ProcessLookupError:
            return False

    def finish(self, process: subprocess.Popen[str], /) -> bool:
        """Remove remaining owned processes and return whether members survived the parent exit.

        Query the Windows job or check the process group before terminating members.
        On Windows, wait until the owned job is empty before returning.
        Retained handles also confirm native exit; snapshots do not freeze membership.
        On Portable Operating System Interface (POSIX) systems, check owned group members.
        Descendants that leave that group are outside this result and cleanup.
        """
        if os.name == "nt":
            try:
                return bool(self._active_job_processes())
            finally:
                self._close_job()
        surviving = self._group_exists(process.pid)
        self.terminate(process)
        return surviving

    def terminate(self, process: subprocess.Popen[str], /) -> None:
        """Terminate the owned processes, including children whose parent has exited.

        On Windows, confirm empty job accounting and native exit of retained member handles.
        Members created and removed between snapshots have no retained handle guarantee.
        On Portable Operating System Interface (POSIX) systems, signal only the owned group.
        Request termination, then force termination after a bounded wait.
        Children normally inherit this group. Detached descendants are outside these signals.
        Wait for a running parent process to exit.
        """
        if os.name == "nt":
            self._close_job()
        else:
            for signal_number in (signal.SIGTERM, int(vars(signal).get("SIGKILL", signal.SIGTERM))):
                try:
                    cast(Callable[[int, int], None], vars(os)["killpg"])(process.pid, signal_number)
                except ProcessLookupError:
                    break
                if signal_number == signal.SIGTERM:
                    deadline = time.monotonic() + 1.0
                    while self._group_exists(process.pid) and time.monotonic() < deadline:
                        time.sleep(0.02)
        if process.poll() is None:
            process.wait(timeout=5)
