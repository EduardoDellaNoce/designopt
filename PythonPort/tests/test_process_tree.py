"""Check that an owned process tree is killed on every exit path of its block.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import pytest

from tooling.process_tree import owned_process

BLOCK = "import threading; threading.Event().wait()"


def _alive(process_id: int) -> bool:
    """Return whether the operating system reports the process as running."""
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x00100000, False, process_id)
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 0x102
        finally:
            kernel.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(process_id, 0)
    except ProcessLookupError:
        return False
    return True


def _kill(process_id: int) -> None:
    """Remove a process that a failed check left running."""
    if _alive(process_id):
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(process_id), "/F"], check=False, timeout=10)
        else:
            os.kill(process_id, 9)


@pytest.mark.parametrize("exit_path", ["exit", "timeout", "cancellation"])
def test_owned_tree_is_killed_on_every_exit_path(tmp_path: Path, exit_path: str) -> None:
    child = (
        "import subprocess,sys; "
        f"p=subprocess.Popen([sys.executable,'-c',{BLOCK!r}]); print(p.pid,flush=True)"
        + ("" if exit_path == "exit" else f"; {BLOCK}")
    )
    expected: AbstractContextManager[object] = {
        "exit": nullcontext(),
        "timeout": pytest.raises(subprocess.TimeoutExpired),
        "cancellation": pytest.raises(KeyboardInterrupt),
    }[exit_path]
    grandchild = 0
    process: subprocess.Popen[bytes] | None = None
    try:
        with (
            expected,
            owned_process(
                (sys.executable, "-c", child),
                cwd=tmp_path,
                env=dict(os.environ),
                stdout=subprocess.PIPE,
            ) as process,
        ):
            assert process.stdout is not None
            grandchild = int(process.stdout.readline())
            assert _alive(grandchild)
            if exit_path == "exit":
                assert process.wait(timeout=60) == 0
            elif exit_path == "timeout":
                process.wait(timeout=0.1)
            else:
                raise KeyboardInterrupt
        assert process.poll() is not None
        assert not _alive(grandchild)
    finally:
        if grandchild:
            _kill(grandchild)
        if process is not None and process.stdout is not None:
            process.stdout.close()


def test_owned_tree_cleanup_spares_unowned_processes(tmp_path: Path) -> None:
    independent = subprocess.Popen((sys.executable, "-c", BLOCK))
    try:
        with owned_process(
            (sys.executable, "-c", "pass"), cwd=tmp_path, env=dict(os.environ)
        ) as process:
            assert process.wait(timeout=60) == 0
        assert independent.poll() is None
    finally:
        independent.kill()
        independent.wait(timeout=10)
