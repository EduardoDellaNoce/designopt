"""Timestamped run directories and scoped file logging.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import logging
import re
import shutil
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TextIO

import numpy as np

_INVALID_FOLDER_CHARACTER = re.compile(r'[<>:"|?*/\\]')
_DIAGNOSTIC_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z]\w*(?::[A-Za-z]\w*)+$")


class _TeeTextIO:
    """Write text to the active console stream and a run archive."""

    def __init__(self, console: TextIO, archive: TextIO) -> None:
        """Store the console and archive streams owned by the active context."""
        self._console = console
        self._archive = archive

    @property
    def encoding(self) -> str | None:
        """Return the console encoding when one is available.

        Returns
        -------
        str or None
            Encoding reported by the original console stream, or ``None`` if
            the stream does not specify one.
        """

        return self._console.encoding

    def write(self, text: str) -> int:
        """Write one string to both owned destinations.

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
        """Flush both destinations."""

        self._console.flush()
        self._archive.flush()

    def isatty(self) -> bool:
        """Preserve the terminal property of the original console.

        Returns
        -------
        bool
            Result of calling ``isatty`` on the original console stream.
        """

        return self._console.isatty()


def get_date_time(include_milliseconds: bool = False) -> str:
    """Return a portable local timestamp for result folders.

    Parameters
    ----------
    include_milliseconds : bool, default=False
        Append a three-digit millisecond field when true.

    Returns
    -------
    str
        ``YYYY-MM-DD_HH-MM-SS`` or ``YYYY-MM-DD_HH-MM-SS-mmm``.
    """

    if not isinstance(include_milliseconds, bool):
        raise TypeError("include_milliseconds must be boolean")
    now = datetime.now()
    timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
    return f"{timestamp}-{now.microsecond // 1000:03d}" if include_milliseconds else timestamp


def get_number_digits_integer(values: object) -> np.ndarray:
    """Count base-ten digits to the left of the decimal point.

    Parameters
    ----------
    values : array_like
        Real numeric values of any shape.

    Returns
    -------
    numpy.ndarray
        Integer digit counts with the input shape.

    Signs are not counted. Zero, NaN, and infinity receive one digit. The
    integer result has the same shape as ``values``.
    """

    array = np.asarray(values)
    if np.iscomplexobj(array) or not np.issubdtype(array.dtype, np.number):
        raise ValueError("values must be real numeric values")
    with np.errstate(divide="ignore", invalid="ignore"):
        digits = np.floor(np.log10(np.abs(array.astype(np.float64)))) + 1
    return np.asarray(np.where(np.isfinite(digits), digits, 1), dtype=np.int64)


class ConsoleLoggingError(RuntimeError):
    """Logging error carrying an optional diagnostic identifier.

    Parameters
    ----------
    message : str
        Human-readable formatted error message.
    diagnostic_identifier : str, optional
        Colon-delimited compatibility identifier.
    """

    def __init__(self, message: str, *, diagnostic_identifier: str | None = None) -> None:
        """Initialize the exception and retain its compatibility identifier."""
        super().__init__(message)
        self.diagnostic_identifier = diagnostic_identifier


class ConsoleLogging:
    """Severity-level logging facade backed by :mod:`logging`.

    Parameters
    ----------
    severity_log_level : str or int, default="INFO"
        Threshold name from ``ALL``, ``TRACE``, ``DEBUG``, ``INFO``, ``WARN``,
        ``ERROR``, ``OFF`` or the corresponding one-based integer 1--7.
    streams : iterable of text streams, optional
        Additional destinations receiving formatted messages without added
        terminators.
    logger : logging.Logger, optional
        Logger receiving enabled records; defaults to ``designopt.console``.
    """

    severity_level_names = ("ALL", "TRACE", "DEBUG", "INFO", "WARN", "ERROR", "OFF")

    def __init__(
        self,
        severity_log_level: str | int = "INFO",
        streams: Iterable[TextIO] = (),
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        """Validate the severity threshold and output streams."""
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
        self.logger = logger or logging.getLogger("designopt.console")

    def _emit(
        self,
        level_index: int,
        message: str,
        *args: object,
        diagnostic_identifier: str | None = None,
    ) -> None:
        """Format and emit one enabled message to the logger and streams."""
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
        """Write an enabled trace-level ``printf``-style message.

        Parameters
        ----------
        message : str
            Format string written when the configured severity enables trace
            messages.
        *args : object
            Values interpolated into ``message`` with the percent operator.
        """

        self._emit(2, message, *args)

    def debug(self, message: str, *args: object) -> None:
        """Write an enabled debug-level ``printf``-style message.

        Parameters
        ----------
        message : str
            Format string written when the configured severity enables debug
            messages.
        *args : object
            Values interpolated into ``message`` with the percent operator.
        """

        self._emit(3, message, *args)

    def info(self, message: str, *args: object) -> None:
        """Write an enabled information-level ``printf``-style message.

        Parameters
        ----------
        message : str
            Format string written when the configured severity enables
            informational messages.
        *args : object
            Values interpolated into ``message`` with the percent operator.
        """

        self._emit(4, message, *args)

    def warn(self, message: str, *args: object) -> None:
        """Write a warning-level message.

        Parameters
        ----------
        message : str
            Format string, or a colon-delimited diagnostic identifier
            when the first item of ``args`` supplies the format string.
        *args : object
            Optional format string after an identifier and values interpolated
            with the percent operator.

        Notes
        -----
        Besides normal ``logging``-style ``message, *args`` calls, an initial
        colon-delimited diagnostic identifier may precede the format
        string. The identifier is metadata only; streams receive the
        formatted human-readable message.
        """

        formatted_message, formatted_args, identifier = _split_diagnostic_identifier(message, args)
        self._emit(
            5,
            formatted_message,
            *formatted_args,
            diagnostic_identifier=identifier,
        )

    def error(self, message: str, *args: object) -> None:
        """Record an error-level message and raise :class:`ConsoleLoggingError`.

        Parameters
        ----------
        message : str
            Format string, or a colon-delimited diagnostic identifier
            when the first item of ``args`` supplies the format string.
        *args : object
            Optional format string after an identifier and values interpolated
            with the percent operator.

        Notes
        -----
        An initial colon-delimited identifier is accepted before the
        actual message, using the same convention as :meth:`warn`.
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
    """Separate an optional diagnostic identifier from standard logging arguments."""

    if _DIAGNOSTIC_IDENTIFIER_PATTERN.fullmatch(message) and args and isinstance(args[0], str):
        return args[0], args[1:], message
    return message, args, None


@dataclass(slots=True)
class RunArchive:
    """Context manager for a unique results folder and scoped console diary.

    Parameters
    ----------
    folder_name : str
        Portable single directory name below ``root/RESULTS``.
    root : pathlib.Path, default=Path.cwd()
        Root under which the result hierarchy is created.
    archive_files : tuple of path_like, optional
        Relative files copied into the run's ``Files`` folder on entry.
    search_folders : tuple of path_like, optional
        Additional folders searched after ``root`` for archive files.
    logger : logging.Logger, optional
        Logger whose records are written to ``Console Output.txt``.
    start_logging : bool, default=True
        Tee standard output/error and attach the file handler while active.

    Attributes
    ----------
    path : pathlib.Path or None
        Created run directory after entering the context.
    """

    folder_name: str
    root: Path = field(default_factory=Path.cwd)
    archive_files: tuple[Path | str, ...] = ()
    search_folders: tuple[Path | str, ...] = ()
    logger: logging.Logger = field(default_factory=lambda: logging.getLogger())
    start_logging: bool = True
    path: Path | None = field(init=False, default=None)
    _handler: logging.FileHandler | None = field(init=False, default=None, repr=False)
    _console_stream: TextIO | None = field(init=False, default=None, repr=False)
    _stdout_previous: TextIO | None = field(init=False, default=None, repr=False)
    _stderr_previous: TextIO | None = field(init=False, default=None, repr=False)

    def __enter__(self) -> RunArchive:
        """Create the run folder, archive files, and start scoped logging."""
        self.path = create_run_directory(self.root, self.folder_name)
        if self.archive_files:
            archive_files(self.path, self.archive_files, (self.root, *self.search_folders))
        if self.start_logging:
            console_path = self.path / "Console Output.txt"
            handler = logging.FileHandler(console_path, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            self.logger.addHandler(handler)
            self._handler = handler
            self._console_stream = console_path.open("a", encoding="utf-8", buffering=1)
            self._stdout_previous = sys.stdout
            self._stderr_previous = sys.stderr
            sys.stdout = _TeeTextIO(sys.stdout, self._console_stream)
            sys.stderr = _TeeTextIO(sys.stderr, self._console_stream)
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        """Restore streams and close logging resources without suppressing errors."""
        if self._stdout_previous is not None:
            sys.stdout = self._stdout_previous
            self._stdout_previous = None
        if self._stderr_previous is not None:
            sys.stderr = self._stderr_previous
            self._stderr_previous = None
        if self._handler is not None:
            self.logger.removeHandler(self._handler)
            self._handler.close()
            self._handler = None
        if self._console_stream is not None:
            self._console_stream.close()
            self._console_stream = None


def save_diary_files(
    folder_name: str,
    archive_file_names: Iterable[Path | str] = (),
    additional_search_folders: Iterable[Path | str] = (),
    *,
    root: Path | str | None = None,
    start_diary: bool = True,
    logger: logging.Logger | None = None,
) -> RunArchive:
    """Create a configured scoped run archive.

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

    Returns
    -------
    RunArchive
        Unentered context manager. Its ``path`` is populated by ``with``.

    Notes
    -----
    Use the returned object as a context manager. This gives Python callers the
    result-folder and console-diary lifetime of the ``with`` block while
    keeping stream and handler ownership explicit. Standard output, standard error,
    and records sent to the configured logger are retained until the context exits.
    """

    return RunArchive(
        folder_name=folder_name,
        root=Path.cwd() if root is None else Path(root),
        archive_files=tuple(archive_file_names),
        search_folders=tuple(additional_search_folders),
        logger=logging.getLogger() if logger is None else logger,
        start_logging=start_diary,
    )


def create_run_directory(root: Path | str, folder_name: str) -> Path:
    """Create a unique timestamped result directory.

    Parameters
    ----------
    root : path_like
        Parent of the ``RESULTS`` hierarchy.
    folder_name : str
        Portable single path component.

    Returns
    -------
    pathlib.Path
        Newly created unique directory.

    Returns ``root/RESULTS/folder_name/timestamp``. Existing timestamps receive
    ``_001``, ``_002``, and subsequent collision suffixes.
    """

    _validate_folder_name(folder_name)
    base = (
        Path(root).resolve()
        / "RESULTS"
        / folder_name
        / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    candidate = base
    index = 1
    while candidate.exists():
        candidate = base.with_name(f"{base.name}_{index:03d}")
        index += 1
    candidate.mkdir(parents=True)
    return candidate


def archive_files(
    run_directory: Path,
    files: Iterable[Path | str],
    search_folders: Iterable[Path | str],
) -> tuple[Path, ...]:
    """Copy requested files into a run's ``Files`` directory.

    Parameters
    ----------
    run_directory : pathlib.Path
        Existing run directory receiving a ``Files`` child.
    files : iterable of path_like
        Relative requested filenames.
    search_folders : iterable of path_like
        Source folders searched in order.

    Notes
    -----
    Only relative, non-traversing names are accepted. Search folders are tried
    in order, missing files produce warnings, and metadata is preserved with
    :func:`shutil.copy2`.

    Returns
    -------
    tuple of pathlib.Path
        Destination paths for files that were found and copied.
    """

    archive_directory = run_directory / "Files"
    archive_directory.mkdir(exist_ok=True)
    search_paths = tuple(Path(folder).resolve() for folder in search_folders)
    copied: list[Path] = []
    for file in files:
        requested = Path(file)
        if requested.is_absolute() or ".." in requested.parts:
            raise ValueError("archive file names must be relative and may not traverse parents")
        source = next(
            (folder / requested for folder in search_paths if (folder / requested).is_file()),
            None,
        )
        if source is None:
            logging.getLogger(__name__).warning("archive file %s was not found", file)
            continue
        target = archive_directory / source.name
        shutil.copy2(source, target)
        copied.append(target)
    return tuple(copied)


def _validate_folder_name(value: str) -> None:
    """Require one nonempty portable directory name without traversal."""
    if (
        not isinstance(value, str)
        or not value
        or value in {".", ".."}
        or _INVALID_FOLDER_CHARACTER.search(value)
        or Path(value).name != value
    ):
        raise ValueError("folder_name must be one portable name without path traversal")
