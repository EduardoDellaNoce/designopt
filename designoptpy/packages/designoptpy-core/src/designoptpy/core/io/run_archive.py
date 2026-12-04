# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Create run folders, archive run input files, and record console output.

A run folder keeps what one script run used and printed, so the run can be inspected later.

Folder hierarchy: the run folder is ``<root>/RESULTS/<folder_name>/<timestamp>``, or
``<results_folder>/<folder_name>/<timestamp>``. The timestamp is the local time as
``YYYY-MM-DD_HH-MM-SS``, with hyphens because Windows names cannot hold colons. A second run
in the same second gets a numbered suffix. One operating-system call creates the run folder
and fails if it exists, so concurrent callers never share a folder. Every level below the
resolved root or results folder is checked before it is used: a symbolic link or a Windows
junction there raises. A junction is a Windows directory redirection; a reparse point is the
general Windows mechanism behind junctions and other path redirections. This check keeps
every created folder, and every recursive removal after a failed entry, inside the resolved
root.

Console capture: :class:`RunArchive` replaces ``sys.stdout`` and ``sys.stderr`` with a tee, a
stream that writes each text to the console and to ``Console Output.txt``. It also attaches a
logging handler that writes to the same file. The standard streams belong to the whole
process, so a capture also records the output of other threads. Capturing contexts therefore
hold a process-wide lock and run one at a time; nested captures in one thread must exit in
last-in, first-out order.

Archive transaction: an update of the ``Files`` folder of a run copies the old archive and the
new files into a staging tree beside it. It then renames the old tree to a backup and the
staging tree to ``Files``, and removes the backup. A failed rename restores the backup, so a
handled failure keeps the old archive. A lock lets one update run at a time, also across
processes, so concurrent updates cannot lose files. If a process is terminated during an
update, the next update recovers from the stored trees. A backup without ``Files`` is the old
archive, and it is restored. A backup beside ``Files`` belongs to a completed update, and it
is removed. A staging tree is never committed; it is removed.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import os
import re
import shutil
import stat
import sys
import threading
import time
import uuid
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, TextIO
from weakref import WeakValueDictionary

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.choices import parse_choice
from designoptpy.core.input_limits import InputLimits
from designoptpy.core.io.outputs import rename_staged
from designoptpy.core.validation import validate_integer

_INVALID_FOLDER_CHARACTER = re.compile(r'[<>:"|?*/\\]')
_STREAM_REDIRECTION_LOCK = threading.RLock()
_STREAM_ARCHIVE_STACK: list[int] = []
_ARCHIVE_LOCKS_GUARD = threading.Lock()
_ARCHIVE_LOCKS: WeakValueDictionary[Path, threading.RLock] = WeakValueDictionary()


class _TeeTextIO:
    """Copy each written text to the console stream and to the archive stream."""

    def __init__(self, console: TextIO, archive: TextIO) -> None:
        """Borrow both open text streams; the wrapper never closes them."""
        self._console = console
        self._archive = archive

    @property
    def encoding(self) -> str | None:
        """Encoding of the console stream, or None if it reports none."""

        return self._console.encoding

    def write(self, text: str) -> int:
        """Write ``text`` to the console, then to the archive; return the console count."""

        console_count = self._console.write(text)
        self._archive.write(text)
        return console_count

    def flush(self) -> None:
        """Flush the console stream, then the archive stream."""

        self._console.flush()
        self._archive.flush()

    def isatty(self) -> bool:
        """Return whether the console stream is a terminal."""

        return self._console.isatty()


def get_date_time(include_milliseconds: bool = False) -> str:
    """Read the local clock and return a timestamp that is valid in folder names on every system.

    Parameters
    ----------
    include_milliseconds : bool, default=False
        Append the milliseconds as a three-digit field.

    Returns
    -------
    str
        ``YYYY-MM-DD_HH-MM-SS`` or ``YYYY-MM-DD_HH-MM-SS-mmm``. Hyphens replace colons, which
        Windows names cannot hold.

    Raises
    ------
    TypeError
        If ``include_milliseconds`` is not a Boolean.
    """

    if not isinstance(include_milliseconds, bool):
        raise TypeError("include_milliseconds must be boolean")
    now = datetime.now()
    timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
    return f"{timestamp}-{now.microsecond // 1000:03d}" if include_milliseconds else timestamp


def get_number_digits_integer(values: ArrayLike) -> np.ndarray:
    """Count the decimal digits of the integer part of each value, without the sign.

    Finite fractions are truncated toward zero first. Zero, NaN, and the infinities have one
    digit. The count uses repeated integer division by ten, not a logarithm, so it is exact near
    powers of ten and for the most negative integer of each type.

    Parameters
    ----------
    values : array_like
        Real numeric values of any shape. Integer inputs keep their full precision.

    Returns
    -------
    numpy.ndarray of int64
        Digit counts with the input shape, each at least 1.

    Raises
    ------
    ValueError
        If the values are complex or do not have a real numeric data type.
    """

    array = np.asarray(values)
    if np.iscomplexobj(array) or not np.issubdtype(array.dtype, np.number):
        raise ValueError("values must be real numeric values")
    digits = np.ones(array.shape, dtype=np.int64)
    for index, value in enumerate(array.flat):
        magnitude = abs(int(value)) if np.isfinite(value) else 0
        count = 1
        while magnitude >= 10:
            magnitude //= 10
            count += 1
        digits.flat[index] = count
    return digits


class ConsoleLoggingError(RuntimeError):
    """Error that :meth:`ConsoleLogging.error` raises, with the formatted message."""


class ConsoleLogging:
    """Write messages of five severities to a Python logger and to optional streams.

    A threshold selects the messages: a message is written when its severity is at least the
    threshold. ``ALL`` writes every message and ``OFF`` writes none. The logger then applies its
    own level and filters, which this class does not change. Each method takes a percent-style
    format string and its values, as :mod:`logging` does. The methods use these Python levels:
    :meth:`trace` uses ``logging.DEBUG - 5`` (:mod:`logging` has no trace level), and
    :meth:`debug`, :meth:`info`, :meth:`warn`, and :meth:`error` use ``DEBUG``, ``INFO``,
    ``WARNING``, and ``ERROR``. :meth:`error` always raises :class:`ConsoleLoggingError`, also when
    the threshold suppresses the message.

    Parameters
    ----------
    severity_log_level : str or int, default="INFO"
        Threshold: a name of :attr:`severity_level_names` (``ALL``, ``TRACE``, ``DEBUG``,
        ``INFO``, ``WARN``, ``ERROR``, ``OFF``), matched by the choice-name rule of
        :mod:`designoptpy.core.choices`, or its one-based position, 1 to 7.
    streams : iterable of typing.TextIO, default=()
        Extra borrowed streams. Each written message goes to them as is, without a line
        terminator. They are never closed here.
    logger : logging.Logger or None, default=None
        Borrowed logger. None selects ``logging.getLogger("designoptpy.console")``.

    Raises
    ------
    ValueError
        If ``severity_log_level`` is not an accepted name or position.
    TypeError
        If ``severity_log_level`` is neither a string nor an integer (a bool is rejected), or if
        a stream has no ``write`` method.
    """

    severity_level_names = ("ALL", "TRACE", "DEBUG", "INFO", "WARN", "ERROR", "OFF")

    def __init__(
        self,
        severity_log_level: str | int = "INFO",
        streams: Iterable[TextIO] = (),
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        """Validate the threshold and store the streams and the logger; see the class docstring."""
        if isinstance(severity_log_level, str):
            level_name = parse_choice(
                severity_log_level, self.severity_level_names, name="severity_log_level"
            )
            level_index = self.severity_level_names.index(level_name) + 1
        else:
            level_index = validate_integer(severity_log_level, "severity_log_level", minimum=1)
            if level_index > 7:
                raise ValueError("severity_log_level must be a position from 1 to 7")
        self.severity_log_level = level_index
        self.streams = tuple(streams)
        if any(not hasattr(stream, "write") for stream in self.streams):
            raise TypeError("streams must be writable text streams")
        self.logger = logger or logging.getLogger("designoptpy.console")

    def _emit(
        self,
        level_index: int,
        message: str,
        *args: object,
    ) -> None:
        """Write ``message % args`` (or ``message`` alone) if its severity meets the threshold.

        ``level_index`` is the one-based severity position: 2 TRACE, 3 DEBUG, 4 INFO, 5 WARN, or
        6 ERROR. The message goes to the logger and to each stream.
        """
        if self.severity_log_level > level_index:
            return
        formatted = message % args if args else message
        level = {
            2: logging.DEBUG - 5,
            3: logging.DEBUG,
            4: logging.INFO,
            5: logging.WARNING,
            6: logging.ERROR,
        }[level_index]
        self.logger.log(level, formatted)
        for stream in self.streams:
            stream.write(formatted)

    def trace(self, message: str, *args: object) -> None:
        """Write ``message % args`` at trace severity if the threshold allows it."""

        self._emit(2, message, *args)

    def debug(self, message: str, *args: object) -> None:
        """Write ``message % args`` at debug severity if the threshold allows it."""

        self._emit(3, message, *args)

    def info(self, message: str, *args: object) -> None:
        """Write ``message % args`` at information severity if the threshold allows it."""

        self._emit(4, message, *args)

    def warn(self, message: str, *args: object) -> None:
        """Write ``message % args`` at warning severity if the threshold allows it.

        The method logs a message; it does not use the Python :mod:`warnings` filters.
        """

        self._emit(5, message, *args)

    def error(self, message: str, *args: object) -> None:
        """Write ``message % args`` at error severity if the threshold allows it, then raise.

        Raises
        ------
        ConsoleLoggingError
            Always, with the formatted message, also when the threshold suppresses the message.
        """

        self._emit(6, message, *args)
        raise ConsoleLoggingError(message % args if args else message)


@dataclass(slots=True)
class RunArchive:
    """Create a run folder, archive input files, and record console output during a ``with`` block.

    Not yet in DesignOptRs: the DesignOptRs counterpart is incomplete (file archiving and console
    capture are lesson code in designopt-examples, no library component). This contract can
    change in DesignOptPy alone.

    Entering the block creates the run folder (:func:`create_run_directory`) and copies the
    archive files into its ``Files`` folder (:func:`archive_files`). It writes
    ``Resource Policy.json`` when input limits or work estimates are given, and it starts the
    recording. Leaving the block stops the recording and closes its files, also after an
    exception. The module docstring explains the folder hierarchy and the console capture. An
    instance can be entered again after exit, but not while it is active.

    Parameters
    ----------
    folder_name : str
        One portable folder name for the run category (see :func:`create_run_directory`).
    root : pathlib.Path, default=Path.cwd()
        Root of the ``RESULTS`` hierarchy and first folder searched for archive files. The
        default is the current folder at construction.
    archive_files : tuple of path_like, default=()
        Relative paths of the files to copy into ``Files`` on entry.
    search_folders : tuple of path_like, default=()
        Folders searched after ``root`` for the archive files.
    logger : logging.Logger, default=logging.getLogger()
        Logger whose records go to ``Console Output.txt`` while the block is active. The
        default is the root logger.
    start_logging : bool, default=True
        Record to ``Console Output.txt``: attach a file handler to ``logger`` and, with
        ``capture_console``, also copy standard output and standard error into the file.
        False records nothing.
    input_limits : InputLimits or None, default=None
        Input limits of the run, written to ``Resource Policy.json`` on entry. None writes no
        limits.
    work_estimates : mapping of str to number, default={}
        Named, finite, nonnegative work estimates, written beside the input limits.
    capture_console : bool, default=True
        Also capture the process-wide standard output and standard error. Capturing contexts
        run one at a time and also record the output of other threads. False records only
        ``logger``; use it with a task-specific logger for concurrent work.
    results_folder : pathlib.Path or None, default=None
        Direct parent of the run category: the run folder is
        ``results_folder/folder_name/<timestamp>``. None uses ``root/RESULTS``.

    Attributes
    ----------
    path : pathlib.Path or None
        Run folder of the last successful entry; None before the first entry and after a
        failed entry.

    Raises
    ------
    RuntimeError
        On entry, if the instance is already active. On exit, if capturing contexts exit in an
        order other than last-in, first-out.
    TypeError, ValueError
        On entry, if the input limits, work estimates, folder name, or archive files are
        invalid, or a level of the hierarchy is a symbolic link or a Windows junction.
    OSError
        On entry, if a folder or file cannot be created or copied, including the
        ``FileExistsError`` and ``TimeoutError`` of :func:`archive_files`.
    """

    folder_name: str
    root: Path = field(default_factory=Path.cwd)
    archive_files: tuple[Path | str, ...] = ()
    search_folders: tuple[Path | str, ...] = ()
    logger: logging.Logger = field(default_factory=lambda: logging.getLogger())
    start_logging: bool = True
    input_limits: InputLimits | None = None
    work_estimates: Mapping[str, int | float] = field(default_factory=dict)
    capture_console: bool = True
    results_folder: Path | None = None
    path: Path | None = field(init=False, default=None)
    _handler: logging.FileHandler | None = field(init=False, default=None, repr=False)
    _console_stream: TextIO | None = field(init=False, default=None, repr=False)
    _stdout_previous: TextIO | None = field(init=False, default=None, repr=False)
    _stderr_previous: TextIO | None = field(init=False, default=None, repr=False)
    _owns_stream_lock: bool = field(init=False, default=False, repr=False)
    _active: bool = field(init=False, default=False, repr=False)

    def __enter__(self) -> RunArchive:
        """Create the run folder and start the recording; see the class docstring.

        The input limits and work estimates are validated before the folder is created. If a later
        step fails, the method closes what it opened, removes the new run folder, and re-raises.

        Returns
        -------
        RunArchive
            This instance, with :attr:`path` set to the new run folder.
        """
        if self._active:
            raise RuntimeError("RunArchive instance is already active")
        resource_evidence = _resource_evidence_text(self.input_limits, self.work_estimates)
        self.path = create_run_directory(
            self.root, self.folder_name, results_folder=self.results_folder
        )
        run_parent = self.path.parent.resolve(strict=True)
        self._active = True
        try:
            if self.archive_files:
                archive_files(self.path, self.archive_files, (self.root, *self.search_folders))
            if resource_evidence is not None:
                evidence_path = self.path / "Resource Policy.json"
                temporary_path = self.path / ".resource-policy.tmp"
                temporary_path.write_text(resource_evidence, encoding="utf-8")
                rename_staged(temporary_path, evidence_path)
            if self.start_logging:
                if self.capture_console:
                    _STREAM_REDIRECTION_LOCK.acquire()
                    self._owns_stream_lock = True
                console_path = self.path / "Console Output.txt"
                handler = logging.FileHandler(console_path, encoding="utf-8")
                handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
                self.logger.addHandler(handler)
                self._handler = handler
                if self.capture_console:
                    self._console_stream = console_path.open("a", encoding="utf-8", buffering=1)
                    self._stdout_previous = sys.stdout
                    self._stderr_previous = sys.stderr
                    sys.stdout = _TeeTextIO(sys.stdout, self._console_stream)
                    sys.stderr = _TeeTextIO(sys.stderr, self._console_stream)
                    _STREAM_ARCHIVE_STACK.append(id(self))
        except BaseException:
            try:
                self._close_logging_resources()
            finally:
                self._release_stream_lock()
                self._active = False
                assert self.path is not None
                _remove_failed_run_directory(self.path, run_parent)
                self.path = None
            raise
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        """Stop the recording and close its files; an exception from the block propagates.

        Raises
        ------
        RuntimeError
            If capturing contexts exit in an order other than last-in, first-out.
        """
        if self._owns_stream_lock and (
            not _STREAM_ARCHIVE_STACK or _STREAM_ARCHIVE_STACK[-1] != id(self)
        ):
            raise RuntimeError("RunArchive logging contexts must exit in last-in, first-out order")
        if self._owns_stream_lock:
            _STREAM_ARCHIVE_STACK.pop()
        try:
            self._close_logging_resources()
        finally:
            self._release_stream_lock()
            self._active = False

    def _close_logging_resources(self) -> None:
        """Restore the saved console streams, then detach and close the handler and console file.

        A ``finally`` block closes the console file even if the handler cleanup fails. The stream
        lock is released separately.
        """
        if self._stdout_previous is not None:
            sys.stdout = self._stdout_previous
            self._stdout_previous = None
        if self._stderr_previous is not None:
            sys.stderr = self._stderr_previous
            self._stderr_previous = None
        handler, self._handler = self._handler, None
        console_stream, self._console_stream = self._console_stream, None
        try:
            if handler is not None:
                try:
                    self.logger.removeHandler(handler)
                finally:
                    handler.close()
        finally:
            if console_stream is not None:
                console_stream.close()

    def _release_stream_lock(self) -> None:
        """Release the process-wide stream lock if this instance holds it, at most once."""
        if self._owns_stream_lock:
            self._owns_stream_lock = False
            _STREAM_REDIRECTION_LOCK.release()


def save_diary_files(
    folder_name: str,
    archive_file_names: Iterable[Path | str] = (),
    additional_search_folders: Iterable[Path | str] = (),
    *,
    root: Path | str | None = None,
    start_diary: bool = True,
    logger: logging.Logger | None = None,
    input_limits: InputLimits | None = None,
    work_estimates: Mapping[str, int | float] | None = None,
) -> RunArchive:
    """Return a :class:`RunArchive` with console capture, ready for a ``with`` block.

    Not yet in DesignOptRs: the DesignOptRs counterpart is incomplete (file archiving and console
    capture are lesson code in designopt-examples, no library component). This contract can
    change in DesignOptPy alone.

    Parameters
    ----------
    folder_name : str
        One portable folder name for the run category.
    archive_file_names : iterable of path_like, default=()
        Relative paths of the files to keep with the run.
    additional_search_folders : iterable of path_like, default=()
        Folders searched after ``root`` for the archive files.
    root : path_like or None, default=None
        Root of the ``RESULTS`` hierarchy. None uses the current folder at the call.
    start_diary : bool, default=True
        Record standard output, standard error, and ``logger`` records to
        ``Console Output.txt`` while the block is active.
    logger : logging.Logger or None, default=None
        Logger to record. None selects the root logger.
    input_limits : InputLimits or None, default=None
        Input limits of the run, written to ``Resource Policy.json``.
    work_estimates : mapping of str to number or None, default=None
        Nonnegative work estimates, written beside the input limits. None gives none.

    Returns
    -------
    RunArchive
        Archive that is not entered yet; entering it creates :attr:`RunArchive.path`.
    """

    return RunArchive(
        folder_name=folder_name,
        root=Path.cwd() if root is None else Path(root),
        archive_files=tuple(archive_file_names),
        search_folders=tuple(additional_search_folders),
        logger=logging.getLogger() if logger is None else logger,
        start_logging=start_diary,
        input_limits=input_limits,
        work_estimates={} if work_estimates is None else dict(work_estimates),
    )


def _resource_evidence_text(
    limits: InputLimits | None,
    estimates: Mapping[str, int | float],
) -> str | None:
    """Validate the input limits and work estimates and format them as JSON text for the run folder.

    Returns
    -------
    str or None
        Indented JSON text with the keys ``"policy"`` (the input limits, or null) and
        ``"work_estimates"``; None when there are neither limits nor estimates.

    Raises
    ------
    TypeError
        If ``limits`` is not an :class:`InputLimits` or None, or an estimate is a Boolean or
        not a number.
    ValueError
        If an estimate name is not nonempty text, or an estimate is negative or not finite.
    """

    if limits is not None and not isinstance(limits, InputLimits):
        raise TypeError("input_limits must be InputLimits or None")
    normalized_estimates: dict[str, int | float] = {}
    for name, value in estimates.items():
        if not isinstance(name, str) or not name:
            raise ValueError("work estimate names must be nonempty strings")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("work estimates must be finite nonnegative numbers")
        if not math.isfinite(value) or value < 0:
            raise ValueError("work estimates must be finite nonnegative numbers")
        normalized_estimates[name] = value
    if limits is None and not normalized_estimates:
        return None
    payload = {
        "policy": None if limits is None else dict(limits.as_mapping()),
        "work_estimates": normalized_estimates,
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _remove_failed_run_directory(path: Path, expected_parent: Path) -> None:
    """Remove the run folder that a failed entry created; a missing folder is ignored.

    Raises
    ------
    RuntimeError
        If the path is a link, or its resolved parent is no longer ``expected_parent``. This
        guard keeps the recursive removal inside the folder that the entry created.
    """

    if not path.exists():
        return
    resolved = path.resolve(strict=True)
    if (
        path.is_symlink()
        or path.is_junction()
        or resolved.parent != expected_parent
        or not resolved.is_dir()
    ):
        raise RuntimeError("refusing to clean a failed run directory outside its recorded parent")
    shutil.rmtree(resolved)


def create_run_directory(
    root: Path | str,
    folder_name: str,
    *,
    results_folder: Path | str | None = None,
) -> Path:
    """Create a unique, timestamped run folder in the result hierarchy.

    The module docstring describes the hierarchy, the timestamp, and the link check. Missing
    levels are created; existing levels are reused. A second run in the same second gets the
    suffix ``_001``, then ``_002``, and so on.

    Parameters
    ----------
    root : path_like
        Parent of the ``RESULTS`` folder. It is resolved and created if missing, so a link in
        the root path itself is accepted.
    folder_name : str
        One portable folder name: not empty, not ``.`` or ``..``, and without any of
        ``< > : " | ? * / \\``.
    results_folder : path_like or None, default=None
        Direct parent of ``folder_name``, resolved and created like ``root``. None uses
        ``root/RESULTS``.

    Returns
    -------
    pathlib.Path
        The new run folder.

    Raises
    ------
    ValueError
        If ``folder_name`` is not one portable folder name, or a level below the resolved root
        or results folder is a symbolic link or a Windows junction, also one whose target is
        missing. Nothing is written through such a link.
    OSError
        If a folder cannot be created.
    """

    _validate_folder_name(folder_name)
    parent = Path(root if results_folder is None else results_folder).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    components = ("RESULTS", folder_name) if results_folder is None else (folder_name,)
    for component in components:
        parent = parent / component
        # Check before mkdir: mkdir(exist_ok=True) silently reuses a link to a directory and
        # raises FileExistsError for a link whose target is missing.
        if parent.is_symlink() or parent.is_junction():
            raise ValueError(
                f"run directory level {parent} is a link to {parent.resolve()}; "
                "use a result hierarchy without links"
            )
        parent.mkdir(exist_ok=True)
    base = parent / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    candidate = base
    index = 1
    while True:
        try:
            candidate.mkdir()
        except FileExistsError:
            candidate = base.with_name(f"{base.name}_{index:03d}")
            index += 1
        else:
            return candidate


def archive_files(
    run_directory: Path,
    files: Iterable[Path | str],
    search_folders: Iterable[Path | str],
) -> tuple[Path, ...]:
    """Copy files into the ``Files`` folder of a run, keeping their relative paths.

    Not yet in DesignOptRs: the DesignOptRs counterpart is incomplete (file archiving is lesson
    code in designopt-examples, no library component). This contract can change in DesignOptPy
    alone.

    Each requested path is looked up in the search folders in order; the first folder that
    holds the file supplies it. A file that no folder holds is skipped with a logged warning.
    ``shutil.copy2`` keeps the file metadata. The update is a locked transaction with recovery
    (see the module docstring), so a handled failure keeps the old archive.

    Parameters
    ----------
    run_directory : pathlib.Path
        Existing run folder that receives the ``Files`` folder.
    files : iterable of path_like
        Relative paths of the files. A path cannot be absolute or contain ``..``.
    search_folders : iterable of path_like
        Source folders, searched in order.

    Returns
    -------
    tuple of pathlib.Path
        Destination paths of the copied files, in request order.

    Raises
    ------
    ValueError
        If a requested path is absolute or contains ``..``, a source resolves outside its
        search folder, or the archive, a transaction tree, or the lock file holds a link or a
        redirection.
    FileExistsError
        If two requested paths give the same destination (compared without letter case), or a
        destination already exists in ``Files``.
    TimeoutError
        If another process holds the archive lock for more than 30 s.
    RuntimeError
        If an interrupted update left more than one backup tree, which needs a manual choice.
    OSError
        If copying or renaming fails.

    Notes
    -----
    Each call copies the whole old archive into the staging tree, so the total copy work of
    many calls with one file each grows quadratically with the number of calls. Pass related
    files in one call. Each folder rename goes through
    :func:`~designoptpy.core.io.rename_staged`, which retries a rename that Windows refuses for
    a short time, for example while a virus scanner holds a copied file open.
    """

    resolved_run_directory = run_directory.resolve(strict=True)
    if not resolved_run_directory.is_dir():
        raise ValueError("run_directory must name an existing directory")
    with _exclusive_archive_lock(resolved_run_directory):
        return _archive_files_transaction(
            resolved_run_directory,
            files,
            search_folders,
        )


def _archive_files_transaction(
    run_directory: Path,
    files: Iterable[Path | str],
    search_folders: Iterable[Path | str],
) -> tuple[Path, ...]:
    """Run one archive update while the caller holds the lock of the run folder.

    The function first recovers an interrupted update. It validates every requested destination
    before it copies anything, then stages, renames, and cleans up as described in the module
    docstring. A failure to remove the backup after the commit only logs a warning.

    Returns
    -------
    tuple of pathlib.Path
        Committed destinations of the found files, in request order.

    Raises
    ------
    ValueError, FileExistsError, RuntimeError, OSError
        As for :func:`archive_files`.
    """
    resolved_run_directory = run_directory.resolve(strict=True)
    archive_directory = run_directory / "Files"
    _recover_interrupted_archive_transaction(run_directory, archive_directory)
    if archive_directory.exists():
        _reject_archive_links(archive_directory)
        resolved_archive_directory = archive_directory.resolve(strict=True)
        if (
            not resolved_archive_directory.is_dir()
            or resolved_archive_directory.parent != resolved_run_directory
        ):
            raise ValueError("run archive Files directory must remain inside run_directory")
    search_paths = tuple(Path(folder).resolve() for folder in search_folders)
    requested_sources: list[tuple[Path, Path]] = []
    target_keys: set[str] = set()
    for file in files:
        requested = Path(file)
        if requested.is_absolute() or requested in {Path(), Path(".")} or ".." in requested.parts:
            raise ValueError("archive file names must be relative and may not traverse parents")
        source: Path | None = None
        for folder in search_paths:
            candidate = folder / requested
            if not candidate.is_file():
                continue
            resolved_candidate = candidate.resolve(strict=True)
            if not resolved_candidate.is_relative_to(folder):
                raise ValueError(f"archive file {file!s} resolves outside its search folder")
            source = resolved_candidate
            break
        if source is None:
            logging.getLogger(__name__).warning("archive file %s was not found", file)
            continue
        target_key = requested.as_posix().casefold()
        if target_key in target_keys:
            raise FileExistsError(f"duplicate archive destination: {requested}")
        target_keys.add(target_key)
        target = archive_directory / requested
        if target.exists():
            raise FileExistsError(f"archive destination already exists: {target}")
        requested_sources.append((requested, source))

    transaction_id = uuid.uuid4().hex
    staging_directory = run_directory / f".Files-stage-{transaction_id}"
    backup_directory = run_directory / f".Files-backup-{transaction_id}"
    try:
        if archive_directory.exists():
            shutil.copytree(archive_directory, staging_directory, symlinks=True)
            _reject_archive_links(staging_directory)
        else:
            staging_directory.mkdir()
        resolved_staging_directory = staging_directory.resolve(strict=True)
        if resolved_staging_directory.parent != resolved_run_directory:
            raise ValueError("run archive staging directory must remain inside run_directory")
        for requested, source in requested_sources:
            target = staging_directory / requested
            target.parent.mkdir(parents=True, exist_ok=True)
            resolved_target_parent = target.parent.resolve(strict=True)
            if not resolved_target_parent.is_relative_to(resolved_staging_directory):
                raise ValueError(
                    f"archive destination for {requested!s} resolves outside the Files folder"
                )
            shutil.copy2(source, target)

        had_archive = archive_directory.exists()
        if had_archive:
            rename_staged(archive_directory, backup_directory)
        try:
            rename_staged(staging_directory, archive_directory)
        except BaseException:
            if had_archive and backup_directory.exists() and not archive_directory.exists():
                rename_staged(backup_directory, archive_directory)
            raise
        if backup_directory.exists():
            try:
                shutil.rmtree(backup_directory)
            except OSError:
                logging.getLogger(__name__).warning(
                    "committed run archive but could not remove backup %s",
                    backup_directory,
                    exc_info=True,
                )
    except BaseException:
        if staging_directory.exists():
            shutil.rmtree(staging_directory)
        raise
    return tuple(archive_directory / requested for requested, _ in requested_sources)


def _recover_interrupted_archive_transaction(
    run_directory: Path,
    archive_directory: Path,
) -> None:
    """Recover the trees that a terminated update left, by the rule of the module docstring.

    Raises
    ------
    RuntimeError
        If more than one backup tree exists; the choice needs a person.
    ValueError
        If a transaction tree holds a link or is not a folder directly in ``run_directory``.
    OSError
        If a tree cannot be restored or removed.
    """
    transaction_pattern = re.compile(r"^\.Files-(stage|backup)-[0-9a-f]{32}$")
    transients = tuple(
        path for path in run_directory.iterdir() if transaction_pattern.fullmatch(path.name)
    )
    backups = tuple(path for path in transients if path.name.startswith(".Files-backup-"))
    stages = tuple(path for path in transients if path.name.startswith(".Files-stage-"))
    if len(backups) > 1:
        raise RuntimeError("multiple interrupted run archive backups require manual recovery")
    resolved_run_directory = run_directory.resolve(strict=True)
    for transient in transients:
        _reject_archive_links(transient)
        if (
            not transient.is_dir()
            or transient.resolve(strict=True).parent != resolved_run_directory
        ):
            raise ValueError(f"invalid run archive transaction tree: {transient}")
    if backups:
        backup = backups[0]
        if archive_directory.exists():
            shutil.rmtree(backup)
        else:
            rename_staged(backup, archive_directory)
    for stage in stages:
        shutil.rmtree(stage)


@contextmanager
def _exclusive_archive_lock(
    run_directory: Path,
    *,
    timeout_seconds: float = 30.0,
) -> Iterator[None]:
    """Hold the thread lock and the file lock of one run folder during a ``with`` block.

    The thread lock serializes callers in this process, and a lock on the file ``.Files.lock``
    serializes other processes. The file lock is released in a ``finally`` block, so an
    exception cannot keep it after the block ends.

    Parameters
    ----------
    run_directory : pathlib.Path
        Existing resolved run folder that holds ``.Files.lock``.
    timeout_seconds : float, default=30.0
        Longest wait for another process to release the file lock.

    Raises
    ------
    ValueError
        If the lock file is a link, a redirection, or not the opened regular file.
    TimeoutError
        If the file lock is still held after ``timeout_seconds``.
    OSError
        If locking or unlocking fails.
    """
    lock_path = run_directory / ".Files.lock"
    with _ARCHIVE_LOCKS_GUARD:
        thread_lock = _ARCHIVE_LOCKS.setdefault(lock_path, threading.RLock())
    with thread_lock, lock_path.open("a+b") as stream:
        _validate_archive_lock_file(lock_path, stream)
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        deadline = time.monotonic() + timeout_seconds
        while True:
            try:
                _lock_one_byte(stream)
                break
            except OSError as error:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"timed out waiting for run archive lock {lock_path}"
                    ) from error
                time.sleep(0.05)
        try:
            yield
        finally:
            _unlock_one_byte(stream)


def _validate_archive_lock_file(path: Path, stream: BinaryIO) -> None:
    """Require that ``path`` is the regular file that ``stream`` opened, with one hard link.

    A link could redirect the lock to a file outside the run folder, and a second hard link could
    let another path share the lock state. Both would break the rule that one lock file
    serializes one archive.

    Raises
    ------
    ValueError
        If the path is a symbolic link or a reparse point, is not a regular file, has more than
        one hard link, or is another file than the opened stream.
    """
    metadata = path.lstat()
    descriptor_metadata = os.fstat(stream.fileno())
    attributes = getattr(metadata, "st_file_attributes", 0)
    if (
        path.is_symlink()
        or attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        or not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or not os.path.samestat(metadata, descriptor_metadata)
    ):
        raise ValueError(f"run archive lock must be an owned regular file: {path}")


def _lock_one_byte(stream: BinaryIO) -> None:
    """Take the operating-system lock on the lock file without waiting; the caller releases it.

    Windows locks the first byte. POSIX (Portable Operating System Interface) systems lock the
    whole file. Every archive writer locks the same file, so either mechanism excludes another
    process. The stream position moves to byte zero.

    Raises
    ------
    OSError
        If another process holds the lock.
    """
    stream.seek(0)
    if os.name == "nt":
        windows_locking = importlib.import_module("msvcrt")
        windows_locking.locking(stream.fileno(), windows_locking.LK_NBLCK, 1)
        return
    posix_locking = importlib.import_module("fcntl")
    posix_locking.flock(
        stream.fileno(),
        posix_locking.LOCK_EX | posix_locking.LOCK_NB,
    )


def _unlock_one_byte(stream: BinaryIO) -> None:
    """Release the lock that :func:`_lock_one_byte` took; the stream stays open at byte zero.

    Raises
    ------
    OSError
        If the operating system cannot release the lock.
    """
    stream.seek(0)
    if os.name == "nt":
        windows_locking = importlib.import_module("msvcrt")
        windows_locking.locking(stream.fileno(), windows_locking.LK_UNLCK, 1)
        return
    posix_locking = importlib.import_module("fcntl")
    posix_locking.flock(stream.fileno(), posix_locking.LOCK_UN)


def _reject_archive_links(root: Path) -> None:
    """Reject a symbolic link or a reparse point anywhere in a tree, ``root`` included.

    The check does not change the tree and does not see changes made during the traversal.

    Raises
    ------
    ValueError
        If ``root`` or an entry below it is a symbolic link or a reparse point.
    """
    pending = [root]
    while pending:
        current = pending.pop()
        metadata = current.lstat()
        attributes = getattr(metadata, "st_file_attributes", 0)
        if current.is_symlink() or attributes & getattr(
            stat,
            "FILE_ATTRIBUTE_REPARSE_POINT",
            0,
        ):
            raise ValueError(f"run archive contains a link or reparse point: {current}")
        if not current.is_dir():
            continue
        with os.scandir(current) as entries:
            pending.extend(Path(entry.path) for entry in entries)


def _validate_folder_name(value: str) -> None:
    """Require one nonempty, portable folder name that cannot lead to another folder.

    The operating system can still reject a name that passes this check.

    Raises
    ------
    ValueError
        If ``value`` is not text, is empty, ``"."``, or ``".."``, contains one of
        ``< > : " | ? * / \\``, or is not a single path component.
    """
    if (
        not isinstance(value, str)
        or not value
        or value in {".", ".."}
        or _INVALID_FOLDER_CHARACTER.search(value)
        or Path(value).name != value
    ):
        raise ValueError("folder_name must be one portable name without path traversal")
