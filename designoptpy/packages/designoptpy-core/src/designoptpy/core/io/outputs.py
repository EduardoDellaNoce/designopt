# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Write a set of output files through temporary files beside their destinations.

On normal completion, replace the destinations with the completed files. On a handled failure,
restore previous file contents. Sibling temporary files support filesystem replacement. Backups
allow recovery after a later replacement fails. A transaction groups file replacements with
recovery after a handled failure. Readers can see intermediate replacements. Recovery does not
cover process termination. :func:`rename_staged` renames one staged file or folder onto its
destination and retries a rename that Windows refuses for a short time.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from os.path import normcase
from pathlib import Path
from shutil import copy2
from sys import exception, platform
from tempfile import NamedTemporaryFile
from time import sleep
from typing import Final

_WINDOWS_RENAME_RETRY_ERRORS: Final[frozenset[int]] = frozenset({5, 32})
"""Windows error codes that ``rename_staged`` retries: access denied (5), sharing violation (32)."""

_STAGED_RENAME_WAITS: Final[tuple[float, ...]] = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 0.64)
"""Waits in seconds before each retry of ``rename_staged``: 1.91 s in all."""


def rename_staged(
    staged: Path,
    destination: Path,
    *,
    rename: Callable[[Path, Path], object] | None = None,
    is_windows: bool = platform == "win32",
    wait: Callable[[float], object] = sleep,
) -> None:
    """Rename a staged file or folder onto its destination, and retry a rename that Windows refuses.

    Behavior: the function calls ``staged.replace(destination)`` once, or ``rename(staged,
    destination)`` when ``rename`` is given. On Windows, a rename that fails with the
    access-denied error (Windows error 5) or the sharing violation (Windows error 32) is tried
    again after waits of 10, 20, 40, 80, 160, 320, 640, and 640 milliseconds: at most nine
    attempts and 1.91 s of waiting in all. The first successful attempt ends the call. When the
    last attempt also fails, its error propagates unchanged. On other systems, and for every
    other error, the function makes one attempt and propagates its error at once.

    Theory: Windows refuses to rename a file while another process holds it open without
    permission to delete or rename it. A folder rename fails in the same way while a file in
    the folder is open. Virus scanners and the search indexer open newly written files for a
    short time, usually well under one second, so a short retry usually succeeds. Each wait
    doubles the previous one up to a cap (a bounded exponential backoff): a short hold costs
    little time, and a longer hold is still covered. The bound keeps a lasting refusal, such as
    a missing permission or a program that keeps the file open, from stalling the caller: the
    same error arrives after about 2 s instead of at once. Other systems allow the rename of an
    open file, so the retry rule does not apply there. DesignOptRs
    ``designopt_core::rename_staged`` has the same behavior.

    Parameters
    ----------
    staged : pathlib.Path
        Complete staged file or folder. The method ``staged.replace`` performs the default
        rename, so a ``Path`` subclass keeps its own ``replace``.
    destination : pathlib.Path
        Final path on the same filesystem. An existing file is replaced; the rules of
        ``Path.replace`` apply to an existing folder.
    rename : callable, optional
        Function that receives ``staged`` and ``destination`` and performs one rename attempt.
        ``None`` uses ``staged.replace(destination)``. Supply it for controlled failure tests.
    is_windows : bool, default=whether the interpreter runs on Windows
        Whether the Windows retry rule applies. Supply it for controlled failure tests.
    wait : callable, default=time.sleep
        Function that receives one wait in seconds and waits for it. Supply it for controlled
        failure tests.

    Returns
    -------
    None
        No value. The staged path has moved to ``destination``.

    Raises
    ------
    OSError
        The error of the last rename attempt, unchanged.
    """

    def rename_once() -> None:
        """Make one rename attempt with ``rename``, or with ``staged.replace`` by default."""
        if rename is None:
            staged.replace(destination)
        else:
            rename(staged, destination)

    for seconds in _STAGED_RENAME_WAITS:
        try:
            rename_once()
        except OSError as error:
            # OSError.winerror exists only on Windows; elsewhere the getattr default applies.
            refused = getattr(error, "winerror", None) in _WINDOWS_RENAME_RETRY_ERRORS
            if not (is_windows and refused):
                raise
        else:
            return
        wait(seconds)
    # The last attempt after the last wait: its error propagates unchanged.
    rename_once()


def _temporary_sibling(destination: Path, *, suffix: str) -> Path:
    """Create and close a temporary file beside the destination.

    A shared filesystem allows the completed file to replace the destination.

    Parameters
    ----------
    destination : pathlib.Path
        Output whose parent already exists.
    suffix : str
        Temporary suffix, preserving a file writer's format for temporary output.

    Returns
    -------
    pathlib.Path
        Existing empty file that the transaction owns and must clean up.
    """
    with NamedTemporaryFile(
        dir=destination.parent, prefix=f".{destination.stem}-", suffix=suffix, delete=False
    ) as temporary:
        return Path(temporary.name)


@contextmanager
def staged_output_files(
    destinations: Sequence[str | Path],
    *,
    replace_output: Callable[[Path, Path], object] | None = None,
) -> Iterator[tuple[Path, ...]]:
    """Stage outputs in temporary files and replace the destinations on a normal block exit.

    The context manager backs up existing destinations before replacement. It restores prior
    contents if a handled replacement fails.

    An object that manages entry and exit from a with block is a context manager. This context
    manager owns temporary files: it creates them and attempts to remove them during exit,
    including after an exception.

    Parameters
    ----------
    destinations : sequence of path_like
        Distinct regular-file destinations in requested order. Missing parent directories
        are created. Existing directories and symbolic links are rejected before yielding
        staging files.
    replace_output : callable, optional
        Supplied function receiving a temporary path and destination. It must replace one
        file atomically: readers see either the old file or the completed replacement, as
        with ``Path.replace``. The default and all recovery replacements use
        :func:`rename_staged`, which retries a rename that Windows refuses for a short time.
        Supplying this function allows controlled filesystem-failure tests.

    Yields
    ------
    tuple of pathlib.Path
        Temporary sibling files in destination order, with matching suffixes. Write complete
        outputs there. A normal exit from the ``with`` block replaces every destination; an
        exception inside the context leaves prior destinations untouched.

    Raises
    ------
    ValueError
        If destinations overlap or include a directory or symbolic link.
    OSError
        If staging, backup, or replacement fails and recovery succeeds.
    BaseExceptionGroup
        If recovery also fails. Its message lists retained backup paths for manual recovery;
        the original failure and recovery failures are kept. Cleanup failures are also
        grouped after attempting every removal.

    Notes
    -----
    Before the first replacement, existing destination bytes and metadata are copied to sibling
    backups. A handled destination-replacement failure restores those files and removes newly
    created destinations. Temporary outputs and recovered backups are removed on exit. The
    context does not lock destinations or provide recovery after process termination, and
    readers may observe intermediate replacements. Callers must control their destinations and
    prevent other writers during the ``with`` block. Archive hierarchies require their separate
    archive recovery procedure. A temporary-file cleanup failure after a successful replacement
    leaves the completed outputs available and reports the retained temporary paths.
    """
    outputs = tuple(Path(destination) for destination in destinations)
    identities = tuple(normcase(str(output.resolve())) for output in outputs)
    if len(set(identities)) != len(identities):
        raise ValueError("destinations must be distinct")
    for output in outputs:
        if output.is_symlink() or (output.exists() and not output.is_file()):
            raise ValueError("destinations must be regular files or absent")
    staged: list[Path] = []
    backups: dict[Path, Path] = {}
    retained_backups: set[Path] = set()
    try:
        for output in outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
            staged.append(_temporary_sibling(output, suffix=output.suffix))
        yield tuple(staged)
        for output in outputs:
            if output.is_symlink() or (output.exists() and not output.is_file()):
                raise ValueError("destinations must remain regular files or absent")
            if output.exists():
                backup = _temporary_sibling(output, suffix=".backup")
                backups[output] = backup
                copy2(output, backup)
        attempted: list[Path] = []
        try:
            for temporary, output in zip(staged, outputs, strict=True):
                attempted.append(output)
                if replace_output is None:
                    rename_staged(temporary, output)
                else:
                    replace_output(temporary, output)
        except BaseException as failure:
            recovery_failures: list[BaseException] = []
            for output in reversed(attempted):
                try:
                    if output in backups:
                        rename_staged(backups[output], output)
                    else:
                        output.unlink(missing_ok=True)
                except BaseException as recovery_failure:
                    recovery_failures.append(recovery_failure)
                    if output in backups:
                        retained_backups.add(backups[output])
            if recovery_failures:
                recovery_paths = ", ".join(str(path) for path in sorted(retained_backups))
                raise BaseExceptionGroup(
                    f"output rollback failed; retained recovery backups: {recovery_paths}",
                    [failure, *recovery_failures],
                ) from None
            raise
    finally:
        cleanup_failures: list[BaseException] = []
        cleanup_paths = (
            *staged,
            *(path for path in backups.values() if path not in retained_backups),
        )
        for temporary in cleanup_paths:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as cleanup_failure:
                cleanup_failures.append(cleanup_failure)
        if cleanup_failures:
            pending_failure = exception()
            if pending_failure is not None:
                cleanup_failures.insert(0, pending_failure)
            raise BaseExceptionGroup("output temporary cleanup failed", cleanup_failures) from None
