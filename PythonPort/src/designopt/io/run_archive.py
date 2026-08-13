"""Timestamped run directories and scoped file logging.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import logging
import re
import shutil
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

_INVALID_FOLDER_CHARACTER = re.compile(r'[<>:"|?*/\\]')


@dataclass(slots=True)
class RunArchive:
    """Context manager for a unique results folder and scoped log handler."""

    folder_name: str
    root: Path = field(default_factory=Path.cwd)
    archive_files: tuple[Path | str, ...] = ()
    search_folders: tuple[Path | str, ...] = ()
    logger: logging.Logger = field(default_factory=lambda: logging.getLogger())
    start_logging: bool = True
    path: Path | None = field(init=False, default=None)
    _handler: logging.FileHandler | None = field(init=False, default=None, repr=False)

    def __enter__(self) -> RunArchive:
        self.path = create_run_directory(self.root, self.folder_name)
        if self.archive_files:
            archive_files(self.path, self.archive_files, (self.root, *self.search_folders))
        if self.start_logging:
            handler = logging.FileHandler(self.path / "Console Output.txt", encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            self.logger.addHandler(handler)
            self._handler = handler
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        if self._handler is not None:
            self.logger.removeHandler(self._handler)
            self._handler.close()
            self._handler = None


def create_run_directory(root: Path | str, folder_name: str) -> Path:
    """Create ``root/RESULTS/folder_name/timestamp`` with collision suffixes."""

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
    """Copy found files into a run's ``Files`` directory."""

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
    if (
        not isinstance(value, str)
        or not value
        or value in {".", ".."}
        or _INVALID_FOLDER_CHARACTER.search(value)
        or Path(value).name != value
    ):
        raise ValueError("folder_name must be one portable name without path traversal")
