"""Resolve logging settings for surrogate learning workflows.

Convert named or numeric severities to logging levels.
None and off disable progress records without changing the selected learning workflow.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import logging


def logging_level(value: int | str | None) -> int | None:
    """Resolve a standard severity, with ``None`` and ``off`` disabling records."""
    if value is None or (isinstance(value, str) and value.casefold() == "off"):
        return None
    if isinstance(value, str):
        level = logging.getLevelName(value.upper())
        if isinstance(level, int):
            return level
    elif isinstance(value, int) and not isinstance(value, bool):
        return value
    raise ValueError("logging_level must be a standard logging level, 'off', or None")
