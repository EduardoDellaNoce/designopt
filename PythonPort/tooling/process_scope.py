"""Owned stage process groups and Windows jobs with bounded cleanup.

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
    """Lifecycle boundary for a stage's immediate process and descendants."""

    def start(
        self, command: tuple[str, ...], environment: dict[str, str], log_stream: TextIO, /
    ) -> subprocess.Popen[str]:
        """Start and attach a worker to the owned execution scope."""

    def finish(self, process: subprocess.Popen[str], /) -> bool:
        """Clean the scope and report whether descendants survived parent completion."""

    def terminate(self, process: subprocess.Popen[str], /) -> None:
        """Terminate every owned worker after timeout or cancellation."""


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
    """Own one stage's worker lifetime independently of its parent's wait result.

    Parameters
    ----------
    workspace : pathlib.Path
        Working directory for the stage.

    Notes
    -----
    Windows uses a kill-on-close Job Object and fails closed if assignment is
    unavailable. POSIX starts a session and always cleans the remaining group,
    including after the leader has exited. Parent success with live descendants
    is reported as abandoned work, not a successful completed stage.
    """

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace
        self._job: Any = None
        self._kernel: Any = None

    def _create_job(self) -> None:
        """Create a Windows job whose closure terminates all member processes."""
        kernel = cast(Any, ctypes).WinDLL("kernel32", use_last_error=True)
        for name, arguments, result in (
            ("CreateJobObjectW", [ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE),
            (
                "SetInformationJobObject",
                [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD],
                wintypes.BOOL,
            ),
            ("AssignProcessToJobObject", [wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
            ("OpenProcess", [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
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
        """Start a stage and attach its worker to the owned group or native job."""
        if os.name == "nt":
            self._create_job()
        try:
            worker = command
            if os.name == "nt":
                # The bootstrap cannot launch the real worker until assignment
                # succeeds, closing the start/attach race for native programs.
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

    def _close_job(self) -> None:
        """Release the native job, terminating any remaining owned workers."""
        if self._job is not None:
            self._kernel.CloseHandle(self._job)
            self._job = None

    def _group_exists(self, process_id: int) -> bool:
        """Check whether a POSIX scope remains, independently of its leader."""
        try:
            cast(Callable[[int, int], None], vars(os)["killpg"])(process_id, 0)
            return True
        except ProcessLookupError:
            return False

    def finish(self, process: subprocess.Popen[str], /) -> bool:
        """Clean owned workers and diagnose descendants left after the parent exit."""
        if os.name == "nt":
            accounting = _Accounting()
            try:
                if not self._kernel.QueryInformationJobObject(
                    self._job,
                    1,
                    ctypes.byref(accounting),
                    ctypes.sizeof(accounting),
                    None,
                ):
                    raise cast(Any, ctypes).WinError(ctypes.get_last_error())
                return bool(accounting.active_processes)
            finally:
                self._close_job()
        surviving = self._group_exists(process.pid)
        self.terminate(process)
        return surviving

    def terminate(self, process: subprocess.Popen[str], /) -> None:
        """Boundedly terminate the complete owned scope, even after its leader exits."""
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
