# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run a command in its own process tree and kill the whole tree when the caller is done.

The test runner and the check runners start pytest, Nox, and static checkers through
``owned_process``. When the ``with`` block ends, every process that the command started is
killed. This happens after a normal exit, after an error such as a timeout, and after
cancellation with Ctrl+C (``KeyboardInterrupt``). Processes that outlive the command's main
process are also killed, so a check cannot leave work running after it reports.

A process tree is a process and all processes that it starts, directly or indirectly.
On Windows, a job object holds the tree: Windows puts each child of a job member into the
same job, and terminating the job terminates every member. The job also has the
kill-on-close limit, so Windows kills the tree if the runner itself exits abnormally.
On Portable Operating System Interface (POSIX) systems, the command starts a new session.
Its children inherit the session's process group, and one signal to the group kills them.
A descendant that deliberately leaves the group or job is outside this cleanup.
"""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from ctypes import wintypes
from pathlib import Path
from typing import IO

# The bootstrap starts the command only after it reads one byte from standard input.
# The parent sends that byte after the bootstrap has joined the job. Thus no child of the
# command can start outside the job. End of input without the byte stops the bootstrap.
# A command that cannot start, such as a missing executable, prints the reason and exits with
# status 127, the shell convention for "command not found". The POSIX path reports the same
# case as an OSError from Popen, which callers also map to 127.
_BOOTSTRAP = """
import subprocess, sys
if not sys.stdin.buffer.read(1):
    sys.exit(127)
try:
    status = subprocess.call(sys.argv[1:])
except OSError as error:
    print(f"Cannot start {sys.argv[1]!r}: {error}", file=sys.stderr, flush=True)
    sys.exit(127)
sys.exit(status)
"""
_KILL_ON_JOB_CLOSE = 0x2000
_EXTENDED_LIMIT_INFORMATION = 9
_BASIC_ACCOUNTING_INFORMATION = 1
_BASIC_PROCESS_ID_LIST = 3
_PROCESS_SET_QUOTA_AND_TERMINATE = 0x0100 | 0x0001
_SYNCHRONIZE = 0x00100000
_LISTED_MEMBERS = 1024
_CLEANUP_SECONDS = 5.0


class _ExtendedLimits(ctypes.Structure):
    """Mirror the Windows JOBOBJECT_EXTENDED_LIMIT_INFORMATION record, flattened."""

    _fields_ = [
        ("per_process_time", ctypes.c_longlong),
        ("per_job_time", ctypes.c_longlong),
        ("flags", wintypes.DWORD),
        ("minimum_working_set", ctypes.c_size_t),
        ("maximum_working_set", ctypes.c_size_t),
        ("active_process_limit", wintypes.DWORD),
        ("affinity", ctypes.c_size_t),
        ("priority_class", wintypes.DWORD),
        ("scheduling_class", wintypes.DWORD),
        *((name, ctypes.c_ulonglong) for name in ("io1", "io2", "io3", "io4", "io5", "io6")),
        ("process_memory_limit", ctypes.c_size_t),
        ("job_memory_limit", ctypes.c_size_t),
        ("peak_process_memory", ctypes.c_size_t),
        ("peak_job_memory", ctypes.c_size_t),
    ]


class _Accounting(ctypes.Structure):
    """Mirror the Windows JOBOBJECT_BASIC_ACCOUNTING_INFORMATION record."""

    _fields_ = [
        *((name, ctypes.c_longlong) for name in ("user", "kernel", "period_user", "period_kernel")),
        *((name, wintypes.DWORD) for name in ("faults", "total", "active", "terminated")),
    ]


class _ProcessIds(ctypes.Structure):
    """Mirror the Windows JOBOBJECT_BASIC_PROCESS_ID_LIST record with room for 1,024 members."""

    _fields_ = [
        ("assigned", wintypes.DWORD),
        ("listed", wintypes.DWORD),
        ("ids", ctypes.c_size_t * _LISTED_MEMBERS),
    ]


@contextmanager
def owned_process(
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    stdout: IO[bytes] | IO[str] | int | None = None,
) -> Iterator[subprocess.Popen[bytes]]:
    """Start ``command`` in a new process tree and kill the tree when the block exits.

    Parameters
    ----------
    command : sequence of str
        Executable and arguments.
    cwd : pathlib.Path
        Working directory of the command.
    env : mapping of str to str
        Complete environment of the command.
    stdout : file object, int, or None, optional
        Destination of the combined standard output and standard error streams, such as a
        log file or ``subprocess.PIPE``. ``None`` uses the caller's streams.

    Yields
    ------
    subprocess.Popen
        The started process. On Windows it is a small bootstrap process whose exit status
        is the exit status of ``command``, or 127 when ``command`` cannot start.

    Raises
    ------
    OSError
        If the process cannot start (POSIX) or cannot join its Windows job.
    TimeoutError
        If a member of the Windows job has not exited five seconds after termination.
        ``TimeoutError`` is a subclass of ``OSError``; it reports a cleanup failure, not a
        command that could not start, so callers must handle it first.

    Notes
    -----
    Cleanup runs when the block exits for any reason, so callers get one guarantee for
    success, failure, timeout, and cancellation. It kills members that are still running,
    including descendants whose parent already exited. The kill is immediate: owned
    processes get no request to stop first.
    """
    if sys.platform != "win32":
        process = subprocess.Popen(
            tuple(command),
            cwd=cwd,
            env=dict(env),
            stdout=stdout,
            stderr=subprocess.STDOUT if stdout is not None else None,
            start_new_session=True,
        )
        try:
            yield process
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        return

    kernel = _kernel32()
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        limits = _ExtendedLimits(flags=_KILL_ON_JOB_CLOSE)
        if not kernel.SetInformationJobObject(
            job, _EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        process = subprocess.Popen(
            (sys.executable, "-c", _BOOTSTRAP, *command),
            cwd=cwd,
            env=dict(env),
            stdin=subprocess.PIPE,
            stdout=stdout,
            stderr=subprocess.STDOUT if stdout is not None else None,
        )
        try:
            assert process.stdin is not None
            try:
                handle = kernel.OpenProcess(_PROCESS_SET_QUOTA_AND_TERMINATE, False, process.pid)
                joined = bool(handle) and kernel.AssignProcessToJobObject(job, handle)
                error = ctypes.get_last_error()
                if handle:
                    kernel.CloseHandle(handle)
                if not joined:
                    raise ctypes.WinError(error)
                process.stdin.write(b"1")
            finally:
                process.stdin.close()
            yield process
        finally:
            _terminate_job(kernel, job)
            process.wait()
    finally:
        kernel.CloseHandle(job)


def _kernel32() -> ctypes.WinDLL:
    """Return the Windows kernel library with the argument types of the job functions.

    No inputs.

    Returns
    -------
    ctypes.WinDLL
        Windows kernel library with ctypes argument and result types configured for job
        operations.
        This helper requires Windows.
    """
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handle, dword = wintypes.HANDLE, wintypes.DWORD
    for name, arguments, result in (
        ("CreateJobObjectW", [ctypes.c_void_p, wintypes.LPCWSTR], handle),
        ("SetInformationJobObject", [handle, ctypes.c_int, ctypes.c_void_p, dword], wintypes.BOOL),
        (
            "QueryInformationJobObject",
            [handle, ctypes.c_int, ctypes.c_void_p, dword, ctypes.c_void_p],
            wintypes.BOOL,
        ),
        ("OpenProcess", [dword, wintypes.BOOL, dword], handle),
        ("AssignProcessToJobObject", [handle, handle], wintypes.BOOL),
        ("TerminateJobObject", [handle, wintypes.UINT], wintypes.BOOL),
        ("WaitForSingleObject", [handle, dword], dword),
        ("CloseHandle", [handle], wintypes.BOOL),
    ):
        function = getattr(kernel, name)
        function.argtypes, function.restype = arguments, result
    return kernel


def _terminate_job(kernel: ctypes.WinDLL, job: int) -> None:
    """Kill every member of the job and wait until each member has exited.

    ``TerminateJobObject`` returns before the members have exited, and the job accounting
    can report no active member before a process has fully exited. A process that has not
    exited can still lock files, so the caller could not yet remove its temporary folders.
    Therefore open a handle to each listed member before the termination and wait until each
    handle reports the exit. Then wait until the accounting reports no active member; this
    covers members that joined after the list was read or did not fit in it.

    Parameters
    ----------
    kernel : ctypes.WinDLL
        Windows kernel library configured by _kernel32.
    job : int
        Open Windows job handle owned by the caller. This helper does not close the job
        handle.

    Returns
    -------
    None
        No return value.
    """
    members = _ProcessIds()
    # The list holds the first members even when the job has more than the record can hold.
    kernel.QueryInformationJobObject(
        job, _BASIC_PROCESS_ID_LIST, ctypes.byref(members), ctypes.sizeof(members), None
    )
    handles = [
        kernel.OpenProcess(_SYNCHRONIZE, False, pid) for pid in members.ids[: members.listed]
    ]
    try:
        kernel.TerminateJobObject(job, 1)
        deadline = time.monotonic() + _CLEANUP_SECONDS
        for handle in filter(None, handles):  # A member that already ended has no handle.
            milliseconds = max(0, int((deadline - time.monotonic()) * 1000))
            if kernel.WaitForSingleObject(handle, milliseconds) != 0:
                raise TimeoutError("An owned process did not exit after job termination.")
        accounting = _Accounting()
        while True:
            if not kernel.QueryInformationJobObject(
                job,
                _BASIC_ACCOUNTING_INFORMATION,
                ctypes.byref(accounting),
                ctypes.sizeof(accounting),
                None,
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            if accounting.active == 0:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError("Owned processes did not exit after job termination.")
            time.sleep(0.02)
    finally:
        for handle in filter(None, handles):
            kernel.CloseHandle(handle)
