"""Resolve logging settings and write progress records for surrogate learning workflows.

Convert named or numeric severities to logging levels.
None and off disable progress records without changing the selected learning workflow.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import logging
from dataclasses import dataclass


def logging_level(value: int | str | None) -> int | None:
    """Resolve a logging severity, with ``None`` and ``off`` disabling records.

    Parameters
    ----------
    value : int, str, or None
        Numeric severity or a case-insensitive logging level name. ``None`` and
        ``"off"`` disable progress records. Boolean values are not severities.

    Returns
    -------
    int or None
        Resolved severity, or ``None`` when progress records are disabled.
        This function does not change a logger or emit records.

    Raises
    ------
    ValueError
        If ``logging_level`` is not a numeric severity or a recognized name.

    Notes
    -----
    Severity describes message importance, such as info, warning, or error.
    The caller uses this threshold to select live progress messages.
    Disabling records does not change the learning decisions.
    """
    if value is None or (isinstance(value, str) and value.casefold() == "off"):
        return None
    if isinstance(value, str):
        level = logging.getLevelName(value.upper())
        if isinstance(level, int):
            return level
    elif isinstance(value, int) and not isinstance(value, bool):
        return value
    raise ValueError("logging_level must be a standard logging level, 'off', or None")


@dataclass(frozen=True, slots=True)
class ProgressLog:
    """Write live progress records of one workflow, or write nothing when disabled.

    Parameters
    ----------
    logger : logging.Logger
        Destination logger.
    level : int or None
        Severity from :func:`logging_level`. None disables every record, including
        warnings.

    Notes
    -----
    A workflow calls these methods while its work occurs, so the records show live
    progress. The logger's own threshold and handlers still decide what is displayed.
    """

    logger: logging.Logger
    level: int | None

    def report(self, message: str, *arguments: object) -> None:
        """Write one progress record at the selected severity."""
        if self.level is not None:
            self.logger.log(self.level, message, *arguments)

    def warning(self, message: str, *arguments: object) -> None:
        """Write one warning record unless progress records are disabled."""
        if self.level is not None:
            self.logger.warning(message, *arguments)
