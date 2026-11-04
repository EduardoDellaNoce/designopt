# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Create timestamped run directories, copy run inputs, and record console output.

Console output is recorded while the run context is active. Each run creates its directory and
a log handler, which sends logging records to its output file. It closes that handler and
restores captured console streams when its ``with`` block ends. Archive updates use locks and
temporary trees to preserve prior files if a copy or replacement fails. Interrupted archive
updates recover from the stored transaction trees when the next update starts.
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

from designoptpy.core.input_limits import InputLimits

_INVALID_FOLDER_CHARACTER = re.compile(r'[<>:"|?*/\\]')
_DIAGNOSTIC_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z]\w*(?::[A-Za-z]\w*)+$")
_STREAM_REDIRECTION_LOCK = threading.RLock()
_STREAM_ARCHIVE_STACK: list[int] = []
_ARCHIVE_LOCKS_GUARD = threading.Lock()
_ARCHIVE_LOCKS: WeakValueDictionary[Path, threading.RLock] = WeakValueDictionary()


class _TeeTextIO:
    """Copy written text to both the active console stream and the run archive."""

    def __init__(self, console: TextIO, archive: TextIO) -> None:
        """Store the streams that receive each console write.

        Parameters
        ----------
        console, archive : typing.TextIO
            Open writable text streams. The console supplies encoding and terminal status.
            This wrapper borrows both streams and does not close them.

        Returns
        -------
        None
            Initialize stream references without writing or copying their contents.
        """
        self._console = console
        self._archive = archive

    @property
    def encoding(self) -> str | None:
        """Return the original console encoding if the stream provides it.

        No input arguments.

        Returns
        -------
        str or None
            Encoding reported by the original console stream, or ``None`` if the stream does
            not specify one.
        """

        return self._console.encoding

    def write(self, text: str) -> int:
        """Write the same string to the console and archive streams.

        Parameters
        ----------
        text : str
            Text forwarded first to the console and then to the archive.

        Returns
        -------
        int
            Character count reported by the original console stream.
        """

        console_count = self._console.write(text)
        self._archive.write(text)
        return console_count

    def flush(self) -> None:
        """Flush the console stream and archive stream.

        No input arguments.

        Returns
        -------
        None
            Forward ``flush()`` first to the console and then to the archive.

        Notes
        -----
        Flushing sends buffered text to each stream's destination instead of retaining it in
        memory.
        """

        self._console.flush()
        self._archive.flush()

    def isatty(self) -> bool:
        """Return whether the original console stream is a terminal.

        No input arguments.

        Returns
        -------
        bool
            Result of calling ``isatty`` on the original console stream.
        """

        return self._console.isatty()


def get_date_time(include_milliseconds: bool = False) -> str:
    """Read the local clock and return a portable timestamp for result-folder names.

    Parameters
    ----------
    include_milliseconds : bool, default=False
        Append a three-digit millisecond field when true.

    Returns
    -------
    str
        ``YYYY-MM-DD_HH-MM-SS`` or ``YYYY-MM-DD_HH-MM-SS-mmm``.

    Raises
    ------
    TypeError
        If include_milliseconds is not Boolean.

    Notes
    -----
    Format the local clock with hyphens instead of colons, which are invalid in Windows names.
    Milliseconds use the first three decimal digits of the clock's microsecond field.
    """

    if not isinstance(include_milliseconds, bool):
        raise TypeError("include_milliseconds must be boolean")
    now = datetime.now()
    timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
    return f"{timestamp}-{now.microsecond // 1000:03d}" if include_milliseconds else timestamp


def get_number_digits_integer(values: ArrayLike) -> np.ndarray:
    """Count decimal digits in the integer magnitude, excluding the sign.

    Truncate finite fractions toward zero before counting. Zero, NaN, and infinity receive one
    digit.

    Parameters
    ----------
    values : array_like
        Real numeric values of any shape. Integer inputs retain their full precision.

    Returns
    -------
    numpy.ndarray
        ``int64`` digit counts with the input shape, each at least one.

    Raises
    ------
    ValueError
        If values are complex or do not have a real numeric array type.

    Notes
    -----
    Repeated integer division by ten removes one decimal digit at each step.
    This avoids logarithm rounding near powers of ten and preserves signed integer minima.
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
    """Store a logging error and its optional diagnostic identifier.

    Parameters
    ----------
    message : str
        Human-readable formatted error message.
    diagnostic_identifier : str, optional
        Colon-delimited compatibility identifier.
    """

    def __init__(self, message: str, *, diagnostic_identifier: str | None = None) -> None:
        """Initialize a logging exception with its formatted message and diagnostic identifier.

        Parameters
        ----------
        message : str
            Human-readable message stored in the inherited exception arguments.
        diagnostic_identifier : str or None, optional
            Diagnostic identifier retained unchanged, or no identifier. This
            constructor does not validate its colon-delimited format.

        Returns
        -------
        None
            Initialize this exception without raising it or emitting a log record.
        """
        super().__init__(message)
        self.diagnostic_identifier = diagnostic_identifier


class ConsoleLogging:
    """Provide severity methods through Python :mod:`logging`.

    A threshold selects which message severities are written. Severity expresses importance,
    such as warning or error. Error messages also raise :class:`ConsoleLoggingError`.

    Parameters
    ----------
    severity_log_level : str or int, default="INFO"
        Threshold name from ``ALL``, ``TRACE``, ``DEBUG``, ``INFO``, ``WARN``, ``ERROR``,
        ``OFF`` or the corresponding one-based integer 1--7.
    streams : iterable of text streams, optional
        Additional destinations receiving formatted messages without added terminators.
    logger : logging.Logger, optional
        Logger receiving enabled records; defaults to ``designoptpy.console``.

    Raises
    ------
    ValueError
        If severity_log_level is not an accepted name or integer threshold.
    TypeError
        If a supplied stream does not expose write.

    Notes
    -----
    The object compares the configured severity threshold with each message severity before
    emitting it. The selected Python logger also applies its own filters. Explicit streams
    receive the formatted message directly. The error method raises even when emission is
    disabled.
    """

    severity_level_names = ("ALL", "TRACE", "DEBUG", "INFO", "WARN", "ERROR", "OFF")

    def __init__(
        self,
        severity_log_level: str | int = "INFO",
        streams: Iterable[TextIO] = (),
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        """Validate the logging threshold and retain the supplied output destinations.

        Parameters
        ----------
        severity_log_level : str or int, default="INFO"
            Case-insensitive name in :attr:`severity_level_names` or its one-based index
            from one through seven. Unknown values raise ``ValueError``.
        streams : iterable of typing.TextIO, default=()
            Additional borrowed streams. Each must expose ``write`` or construction raises
            ``TypeError``. The streams are retained as a tuple and are not closed here.
        logger : logging.Logger or None, optional
            Borrowed logger. None selects ``logging.getLogger("designoptpy.console")``.

        Returns
        -------
        None
            Store the threshold index, streams, and logger without emitting a message.

        Notes
        -----
        The threshold controls which calls reach the logger and explicit streams. The
        selected logger also applies its own filters. This constructor does not change those
        filters, and the error method raises regardless of the threshold.
        """
        if isinstance(severity_log_level, str):
            choices = [item.casefold() for item in self.severity_level_names]
            try:
                level_index = choices.index(severity_log_level.casefold()) + 1
            except ValueError as error:
                raise ValueError("logging level not accepted") from error
        elif isinstance(severity_log_level, int) and 1 <= severity_log_level <= 7:
            level_index = severity_log_level
        else:
            raise ValueError("logging level not accepted")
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
        diagnostic_identifier: str | None = None,
    ) -> None:
        """If the severity is enabled, format the message and write it to the logger and streams.

        Parameters
        ----------
        level_index : int
            One-based severity index: 2 TRACE, 3 DEBUG, 4 INFO, 5 WARN, 6 ERROR.
        message : str
            Percent-style format string.
        *args : object
            Values interpolated into ``message`` with the percent operator. Without values,
            ``message`` is written unchanged.
        diagnostic_identifier : str, optional
            Diagnostic identifier attached to the log record as ``diagnostic_identifier``.

        Returns
        -------
        None
            Write enabled messages to the logger and supplied streams. Disabled messages
            produce no output. No newline is added to explicit streams.

        Notes
        -----
        A message is emitted when ``level_index`` is at least the configured threshold, so
        threshold 1 (ALL) emits everything and threshold 7 (OFF) emits nothing. TRACE maps to
        the Python level ``logging.DEBUG - 5``, because :mod:`logging` has no trace level. The
        other indices map to ``DEBUG``, ``INFO``, ``WARNING``, and ``ERROR``.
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
        if diagnostic_identifier is None:
            self.logger.log(level, formatted)
        else:
            self.logger.log(
                level,
                formatted,
                extra={"diagnostic_identifier": diagnostic_identifier},
            )
        for stream in self.streams:
            stream.write(formatted)

    def trace(self, message: str, *args: object) -> None:
        """If trace logging is enabled, write the message with its supplied formatting arguments.

        Parameters
        ----------
        message : str
            Format string written when the configured severity enables trace messages.
        *args : object
            Values interpolated into ``message`` with the percent operator.

        Returns
        -------
        None
            Emit an enabled trace message through :meth:`_emit`; otherwise do nothing.
        """

        self._emit(2, message, *args)

    def debug(self, message: str, *args: object) -> None:
        """If debug logging is enabled, write the message with its supplied formatting arguments.

        Parameters
        ----------
        message : str
            Format string written when the configured severity enables debug messages.
        *args : object
            Values interpolated into ``message`` with the percent operator.

        Returns
        -------
        None
            Emit an enabled debug message through :meth:`_emit`; otherwise do nothing.
        """

        self._emit(3, message, *args)

    def info(self, message: str, *args: object) -> None:
        """If information logging is enabled, write the message with its formatting arguments.

        Parameters
        ----------
        message : str
            Format string written when the configured severity enables informational
            messages.
        *args : object
            Values interpolated into ``message`` with the percent operator.

        Returns
        -------
        None
            Emit an enabled information message through :meth:`_emit`; otherwise do nothing.
        """

        self._emit(4, message, *args)

    def warn(self, message: str, *args: object) -> None:
        """If warning logging is enabled, write the message and its optional identifier.

        Parameters
        ----------
        message : str
            Format string, or a colon-delimited diagnostic identifier when the first
            item of ``args`` supplies the format string.
        *args : object
            Optional format string after an identifier and values interpolated with the
            percent operator.

        Returns
        -------
        None
            The method emits an enabled warning message through :meth:`_emit`; otherwise it
            does nothing. It logs a message; it does not use Python warning filters.

        Notes
        -----
        Besides normal ``logging``-style ``message, *args`` calls, an initial colon-delimited
        diagnostic identifier may precede the format string. The identifier is
        metadata only; streams receive the formatted human-readable message.
        """

        formatted_message, formatted_args, identifier = _split_diagnostic_identifier(message, args)
        self._emit(
            5,
            formatted_message,
            *formatted_args,
            diagnostic_identifier=identifier,
        )

    def error(self, message: str, *args: object) -> None:
        """Raise ConsoleLoggingError and record the message when error emission is enabled.

        Parameters
        ----------
        message : str
            Format string, or a colon-delimited diagnostic identifier when the first
            item of ``args`` supplies the format string.
        *args : object
            Optional format string after an identifier and values interpolated with the
            percent operator.

        Returns
        -------
        None
            No normal return. The method raises ``ConsoleLoggingError`` even when error emission
            is disabled.

        Raises
        ------
        ConsoleLoggingError
            Always, carrying the formatted message and any supplied diagnostic identifier.

        Notes
        -----
        An initial colon-delimited identifier is accepted before the actual message,
        using the same convention as :meth:`warn`.
        """

        formatted_message, formatted_args, identifier = _split_diagnostic_identifier(message, args)
        self._emit(
            6,
            formatted_message,
            *formatted_args,
            diagnostic_identifier=identifier,
        )
        raise ConsoleLoggingError(
            formatted_message % formatted_args if formatted_args else formatted_message,
            diagnostic_identifier=identifier,
        )


def _split_diagnostic_identifier(
    message: str,
    args: tuple[object, ...],
) -> tuple[str, tuple[object, ...], str | None]:
    """Separate the optional diagnostic identifier, message, and formatting arguments.

    Parameters
    ----------
    message : str
        First positional argument of a logging call.
    args : tuple of object
        Remaining positional arguments.

    Returns
    -------
    message, args, identifier : tuple
        When ``message`` is a colon-delimited identifier such as ``"pkg:id"`` and ``args``
        starts with text, the second argument becomes the message. The rest become the
        formatting arguments, and ``message`` becomes the identifier. Otherwise the inputs
        are returned unchanged with identifier None.
    """

    if _DIAGNOSTIC_IDENTIFIER_PATTERN.fullmatch(message) and args and isinstance(args[0], str):
        return args[0], args[1:], message
    return message, args, None


@dataclass(slots=True)
class RunArchive:
    """Manage a unique results folder, archived inputs, and optional console capture.

    Entering a ``with`` block creates logging resources; leaving it closes them, including after
    an exception. An object that manages this entry and exit is a context manager.
    Console capture temporarily replaces standard output and standard error for the whole
    process. Such captures must run one at a time because other threads share those output
    streams.

    Parameters
    ----------
    folder_name : str
        Portable single directory name below the selected results parent.
    root : pathlib.Path, default=Path.cwd()
        Root under which the result hierarchy is created.
    results_folder : pathlib.Path or None, optional
        Direct parent of the named result hierarchy. None uses ``root/RESULTS``.
        An explicit folder gives ``results_folder/folder_name/timestamp``.
    archive_files : tuple of path_like, optional
        Relative files copied into the run's ``Files`` folder on entry.
    search_folders : tuple of path_like, optional
        Additional folders searched after ``root`` for archive files.
    logger : logging.Logger, optional
        Logger whose records are written to ``Console Output.txt``.
    start_logging : bool, default=True
        Copy standard output/error to both console and log file, and attach the log handler
        while active.
    capture_console : bool, default=True
        Capture process-wide stdout/stderr as well as the selected logger. Such contexts
        serialize and also capture unrelated threads' printing. Set false for logger-only
        capture with a task-specific logger when running concurrent work.
    input_limits : InputLimits | None, optional
        Input limits of the run, recorded in ``Resource Policy.json`` on entry.
    work_estimates : mapping of str to number, optional
        Nonnegative pre-allocation estimates retained with the input limits.

    Attributes
    ----------
    path : pathlib.Path or None
        Created run directory after entering the context.

    Raises
    ------
    RuntimeError
        If an active instance is entered again, or console-capture contexts exit out of order.
    TypeError, ValueError
        If entry configuration, resource evidence, or archive inputs are invalid, or a
        named hierarchy level is a symbolic link or a Windows junction (see
        :func:`create_run_directory`).
    OSError
        If creating files, copying inputs, or opening logging streams fails.

    Notes
    -----
    Each file addition first copies the prior archive so a handled failure can restore it. Batch
    related additions in one call to avoid quadratic cumulative copying. An instance may be
    reused after exit, but entry while it is active raises RuntimeError before creating a second
    directory or attaching resources.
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
        """Create the run folder, copy requested inputs, and attach logging resources.

        No input arguments.

        Returns
        -------
        RunArchive
            This active instance, with path set to its new run directory.

        Raises
        ------
        RuntimeError
            If this instance is already active.
        TypeError, ValueError, OSError
            If the resource evidence, the directory, the archive files, or the logging
            streams cannot be validated or created. See :class:`RunArchive`.

        Notes
        -----
        Validate resource evidence before creating the directory. If later entry work fails,
        close acquired logging resources and remove only the newly created run directory.
        Captured console streams form a nested stack so each exit restores its direct predecessor.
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
                temporary_path.replace(evidence_path)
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
        """Restore console streams and close this context's logging resources.

        Parameters
        ----------
        exc_type, exc_value, traceback : object
            Exception details from the ``with`` block, or None values after a normal exit.
            They are not inspected.

        Returns
        -------
        None
            Restore resources and propagate any exception from the ``with`` block.

        Raises
        ------
        RuntimeError
            If console-capture contexts exit in an order other than last-in, first-out.

        Notes
        -----
        The method returns None, so Python propagates any exception from the ``with`` block.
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
        """Restore console streams and close the logging resources created by this archive.

        No input arguments.

        Returns
        -------
        None
            Restore saved ``sys.stdout`` and ``sys.stderr`` references, detach and close the
            owned handler, and close the owned console file. Clear each owned reference.

        Notes
        -----
        Nested archive contexts restore their direct predecessor. A ``finally`` block closes
        the console file even if handler cleanup fails. The stream lock is released separately.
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
        """If this archive owns the process-wide stream lock, release it.

        No input arguments.

        Returns
        -------
        None
            Clear this instance's ownership flag and release its lock acquisition, or do
            nothing when it owns no acquisition. The flag prevents a second release.
        """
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
    """Create a run-archive context with the supplied configuration.

    The returned object manages entry and exit from a with block, called a context manager. Its
    lifetime defines when the archive's streams and logging handler must be closed.

    Parameters
    ----------
    folder_name : str
        Portable result category name.
    archive_file_names : iterable of path_like, optional
        Relative files to preserve with the run.
    additional_search_folders : iterable of path_like, optional
        Locations searched after ``root``.
    root : path_like, optional
        Results root; the current directory is used when omitted.
    start_diary : bool, default=True
        Enable scoped stdout, stderr, and logger capture.
    logger : logging.Logger, optional
        Logger to attach during the context.
    input_limits : InputLimits | None, optional
        Input limits of the run, retained in ``Resource Policy.json``.
    work_estimates : mapping of str to number, optional
        Nonnegative work estimates retained beside the input limits.

    Returns
    -------
    RunArchive
        Context manager ready for a ``with`` block. Entering that block creates its
        ``path``.

    Notes
    -----
    Use the returned object as a context manager. This ties the result folder and the console
    diary to the lifetime of the ``with`` block and keeps responsibility for closing streams
    and handlers explicit. Standard output, standard error, and records sent to the configured
    logger are retained until the context exits.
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
    """Validate input limits and work estimates, then format them for the run record.

    Parameters
    ----------
    limits : InputLimits or None
        Input limits of the run.
    estimates : mapping of str to number
        Named nonnegative finite work estimates.

    Returns
    -------
    str or None
        Indented JSON (JavaScript Object Notation) text with the keys ``"policy"`` (the input
        limits, or null) and ``"work_estimates"``, or None when both are absent.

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
    """After context entry fails, remove the new run directory created by that entry.

    Parameters
    ----------
    path : pathlib.Path
        Run directory that the failed entry created. A missing path is ignored.
    expected_parent : pathlib.Path
        Resolved parent recorded immediately after creating the run directory.

    Returns
    -------
    None
        Remove the guarded run directory and its contents, or do nothing if it is absent.

    Raises
    ------
    RuntimeError
        If the run path is redirected or its resolved parent changed. This guard limits
        recursive removal to the directory created by this entry.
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
    """Create a unique timestamped result directory under the supplied root.

    A single operating-system directory-creation operation and numbered suffixes prevent
    concurrent callers from selecting the same path.

    Parameters
    ----------
    root : path_like
        Parent of the ``RESULTS`` hierarchy.
    folder_name : str
        Portable single path component.
    results_folder : path_like or None, optional
        Direct results parent. None uses ``root/RESULTS``.

    Returns
    -------
    pathlib.Path
        Newly created unique directory.

    Raises
    ------
    ValueError
        If folder_name is not one portable directory component, or a hierarchy level below
        the resolved results parent is a symbolic link or a Windows junction.
    OSError
        If filesystem directory creation fails.

    Notes
    -----
    The function returns ``root/RESULTS/folder_name/timestamp`` by default. An explicit results
    folder
    gives ``results_folder/folder_name/timestamp``. Existing timestamps receive ``_001``,
    ``_002``, and subsequent collision suffixes.

    The root is resolved first and created if it is missing, so a link in the root path is
    accepted. An explicit results folder is resolved in the same way. Each later level is
    checked and then created or reused one at a time. A level that is a symbolic link or a
    Windows junction (a directory redirection) raises ``ValueError``. It does so before
    anything is written through it, also when the link target is missing. This keeps every
    created directory inside the resolved root. It also matches the cleanup rule of a failed
    :class:`RunArchive` entry, which checks its recorded parent.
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
    """Copy requested files into the run's ``Files`` directory while preserving relative paths.

    A transaction groups archive updates with recovery after failure: a handled failure
    restores the prior data. A lock permits only one update at a time, so concurrent updates
    cannot lose each other's files.

    Parameters
    ----------
    run_directory : pathlib.Path
        Existing run directory receiving a ``Files`` child.
    files : iterable of path_like
        Relative requested filenames.
    search_folders : iterable of path_like
        Source folders searched in order.

    Returns
    -------
    tuple of pathlib.Path
        Destination paths for files that were found and copied.

    Raises
    ------
    ValueError
        If a requested path traverses parents, a source escapes its search root, or an archive
        tree or lock contains an unsafe link or path redirection.
    FileExistsError
        If requested destinations collide or an archived destination already exists.
    TimeoutError
        If another process holds the archive lock beyond its operational wait limit.
    OSError
        If filesystem copying or replacement fails.

    Notes
    -----
    The function accepts only relative names that remain inside the selected directory. Search
    folders are tried in order, and the first folder that contains the file supplies it. A
    missing file produces a logged warning and no destination path. ``shutil.copy2`` preserves
    source metadata. The function copies the prior archive and additions to a temporary tree
    before replacing ``Files``.
    The lock serializes updates so concurrent additions cannot replace each other's state.
    Stored stage and backup trees permit recovery when the next update follows an interruption.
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
    """Copy requested files into a staged tree, then replace the archive with that tree.

    The caller holds the per-run lock for the whole call.

    Parameters
    ----------
    run_directory : pathlib.Path
        Existing resolved run directory whose per-run lock the caller already holds.
    files, search_folders : iterable of path_like
        Relative requested files and ordered source roots.

    Returns
    -------
    tuple of pathlib.Path
        Committed destinations for each found requested file, in request order.

    Raises
    ------
    ValueError, FileExistsError, OSError
        If containment, collision, copying, or replacement checks fail.
    RuntimeError
        If interrupted archive state contains multiple backups and needs manual recovery.

    Notes
    -----
    The lock permits only one update at a time. Temporary copies retain prior files for
    recovery. The function validates all requested destinations before copying. After a failed
    replacement, it restores the prior ``Files`` tree. A cleanup failure after commit emits a
    warning.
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
            archive_directory.replace(backup_directory)
        try:
            staging_directory.replace(archive_directory)
        except BaseException:
            if had_archive and backup_directory.exists() and not archive_directory.exists():
                backup_directory.replace(archive_directory)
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
    """Recover temporary archive directory trees left by process termination.

    Parameters
    ----------
    run_directory : pathlib.Path
        Existing run directory, inspected while its archive lock is held.
    archive_directory : pathlib.Path
        Files destination below run_directory.

    Returns
    -------
    None
        Restore or remove eligible transaction trees in place. A stage is never committed.

    Raises
    ------
    RuntimeError
        If more than one backup tree requires a manual choice.
    ValueError
        If a transaction tree contains a link or escapes the run directory.
    OSError
        If restoring or removing a transaction tree fails.

    Notes
    -----
    Restore prior committed data and discard incomplete updates according to the stored
    transaction state. A backup is prior data when Files is absent; when Files exists, its
    replacement completed and the backup can be removed. Staging trees are never committed here.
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
            backup.replace(archive_directory)
    for stage in stages:
        shutil.rmtree(stage)


@contextmanager
def _exclusive_archive_lock(
    run_directory: Path,
    *,
    timeout_seconds: float = 30.0,
) -> Iterator[None]:
    """Acquire thread and process locks for one run directory, then release both on exit.

    Parameters
    ----------
    run_directory : pathlib.Path
        Existing resolved directory containing the owned .Files.lock file.
    timeout_seconds : float, default=30.0
        Operational limit for waiting on another process. It is not an algorithm speed test.

    Yields
    ------
    None
        Exclusive access to the archive update while the context is active.

    Raises
    ------
    ValueError
        If the lock file is linked, redirected, or not the opened regular file.
    TimeoutError
        If process-lock acquisition exceeds the wait limit.
    OSError
        If filesystem locking or unlocking fails.

    Notes
    -----
    A per-directory thread lock serializes callers in this process. An operating-system file
    lock serializes other processes. Release the file lock in finally so exceptions cannot retain
    the lock after context exit.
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
    """Require an owned regular lock file that the opened stream really refers to.

    Parameters
    ----------
    path : pathlib.Path
        Lock-file path.
    stream : BinaryIO
        Stream opened on ``path``.

    Returns
    -------
    None
        The call returns only when the path and stream identify the same regular file with one
        hard link. The file and stream remain unchanged.

    Raises
    ------
    ValueError
        If the path is a symbolic link or a Windows path redirection (reparse point). Also if
        it is not a regular file, has more than one hard link, or is a different file than the
        opened stream.

    Notes
    -----
    A link could redirect the lock to a file outside the run directory. A second hard link
    could let another path share the same lock state. Both would break the guarantee that one
    lock file serializes one archive.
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
    """Lock the archive synchronization file without waiting inside the operating system.

    Parameters
    ----------
    stream : BinaryIO
        Open lock-file stream with at least one byte.

    Returns
    -------
    None
        Keep the acquired operating-system lock on ``stream``. The caller must release it.
        The stream position moves to byte zero.

    Raises
    ------
    OSError
        If another process holds the lock. The call does not wait.

    Notes
    -----
    Windows locks one byte. POSIX (Portable Operating System Interface) systems lock the
    file. All archive writers use the same lock file, so either mechanism excludes another
    process. The caller owns bounded retry and release.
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
    """Release the synchronization-file lock acquired by :func:`_lock_one_byte`.

    Parameters
    ----------
    stream : BinaryIO
        The stream that holds the lock.

    Returns
    -------
    None
        Release the operating-system lock. The stream remains open at byte zero.

    Raises
    ------
    OSError
        If the operating system cannot release the lock.

    Notes
    -----
    Use the matching one-byte Windows lock release, or the whole-file lock release of POSIX
    (Portable Operating System Interface) systems.
    """
    stream.seek(0)
    if os.name == "nt":
        windows_locking = importlib.import_module("msvcrt")
        windows_locking.locking(stream.fileno(), windows_locking.LK_UNLCK, 1)
        return
    posix_locking = importlib.import_module("fcntl")
    posix_locking.flock(stream.fileno(), posix_locking.LOCK_UN)


def _reject_archive_links(root: Path) -> None:
    """Reject symbolic links and Windows path redirections anywhere in an archive tree.

    Parameters
    ----------
    root : pathlib.Path
        Root of the tree to scan, included in the check.

    Returns
    -------
    None
        Return when the inspected tree contains no links or Windows reparse points.
        No entry is changed. Filesystem changes during traversal are outside this check.

    Raises
    ------
    ValueError
        If the root or any entry below it is a symbolic link or a reparse point. A reparse
        point is the Windows mechanism behind junctions and other path redirections.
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
    """Require one nonempty, portable directory name that cannot traverse to another directory.

    Parameters
    ----------
    value : str
        Candidate result-folder name.

    Returns
    -------
    None
        Return when the candidate passes the single-component name check. No path is created.
        Operating-system restrictions beyond this check can still reject directory creation.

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
