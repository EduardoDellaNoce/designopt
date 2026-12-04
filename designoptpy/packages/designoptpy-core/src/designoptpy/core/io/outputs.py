# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Replace output files only with complete files, and recover the old files after a failure.

A program that writes directly into an output file leaves a partial file when it fails during
the write. Staging avoids this. The program writes each output into a temporary file beside its
destination, and a rename then moves the complete file onto the destination. A rename on one
filesystem is atomic: a reader sees the old file or the new file, never a partial one. The
temporary file must be a sibling of the destination, because a rename cannot move a file to
another filesystem.

:func:`staged_output_files` stages a set of outputs as one transaction: a group of
replacements with recovery after a failure. Before the first rename, it copies each existing
destination to a backup beside it. If a later rename fails, it renames the backups back and
removes the destinations that it created. Limits: each file is replaced atomically, but the
set is not, so a reader can see some new and some old files. No lock keeps other writers
away, and nothing recovers the old files after the process is terminated.

Windows refuses to rename a file while another process holds it open without permission to
delete or rename it. A folder rename fails in the same way while a file in the folder is open.
Virus scanners and the search indexer open newly written files for a short time, usually well
under one second. :func:`rename_staged` therefore retries such a refusal with a bounded
exponential backoff: each wait doubles the previous one, up to a cap. A short hold costs
little time, a longer hold is still covered, and a lasting refusal, such as a missing
permission, still raises after a bounded wait. Other systems allow the rename of an open file.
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

    The function makes one rename attempt. On Windows, an attempt that fails with error 5
    (access denied) or error 32 (sharing violation) is retried after waits of 10, 20, 40, 80,
    160, 320, 640, and 640 ms: at most nine attempts and 1.91 s of waiting. The first successful
    attempt ends the call. On other systems, and for every other error, the first error
    propagates at once. The module docstring explains the retry.

    Parameters
    ----------
    staged : pathlib.Path
        Complete staged file or folder.
    destination : pathlib.Path
        Final path on the same filesystem. An existing file is replaced; the rules of
        ``Path.replace`` apply to an existing folder.
    rename : callable or None, default=None
        Function that receives ``staged`` and ``destination`` and makes one rename attempt.
        None calls ``staged.replace(destination)``, so a ``Path`` subclass keeps its own
        ``replace``. Supply it for controlled failure tests.
    is_windows : bool, default=whether the interpreter runs on Windows
        Whether the Windows retry rule applies. Supply it for controlled failure tests.
    wait : callable, default=time.sleep
        Function that receives one wait in seconds and waits for it. Supply it for controlled
        failure tests.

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
    """Create and close an empty temporary file beside ``destination``; the caller removes it.

    The name starts with ``.<stem>-`` and ends with ``suffix``, so a writer that infers the
    format from the suffix still works.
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
    """Stage outputs in temporary files and replace the destinations when the ``with`` block ends.

    The context manager yields one temporary sibling file per destination; write the complete
    outputs there. A normal exit from the ``with`` block replaces every destination, as a
    transaction with backups (see the module docstring). An exception inside the block leaves
    every destination unchanged. The temporary files and backups are removed on exit, also
    after an exception; only a backup that a failed recovery could not restore is kept.

    Parameters
    ----------
    destinations : sequence of path_like
        Distinct regular-file destinations. Missing parent folders are created. An existing
        folder or symbolic link is rejected before the files are staged, and again before
        the replacement.
    replace_output : callable or None, default=None
        Function that receives a temporary path and its destination and replaces the
        destination atomically, as ``Path.replace`` does. None uses :func:`rename_staged`.
        Recovery always uses :func:`rename_staged`. Supply it for controlled failure tests.

    Yields
    ------
    tuple of pathlib.Path
        Temporary sibling files in destination order, each with the suffix of its destination.

    Raises
    ------
    ValueError
        If destinations are not distinct, or one is or becomes a folder or a symbolic link.
    OSError
        If staging, backup, or replacement fails and the recovery succeeds.
    BaseExceptionGroup
        If the recovery also fails. The message lists the retained backup paths for manual
        recovery, and the group holds the original failure and the recovery failures. Also
        raised when a temporary file or backup cannot be removed; after a successful
        replacement, the new outputs are then in place.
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
