"""Non-widget command and export services for the Box X-Ray application.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable
from typing import Any, cast

_INVALID_FILENAME_CHARACTERS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _filename_component(name: str) -> str:
    """Return a cross-platform-safe filename component for a variable name."""
    component = _INVALID_FILENAME_CHARACTERS.sub("_", name).strip(" .")
    return component[:80] or "variable"


def _import_evaluator(reference: str) -> Callable[..., Any]:
    """Import a ``module:attribute`` reference and return its evaluator."""
    module_name, separator, attribute = reference.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("evaluator reference must use the MODULE:ATTRIBUTE form")
    module = importlib.import_module(module_name)
    try:
        evaluator = getattr(module, attribute)
    except AttributeError as error:
        raise ValueError(f"{module_name} does not define {attribute}") from error
    if (
        not callable(evaluator)
        and not hasattr(evaluator, "evaluate")
        and not hasattr(evaluator, "response")
    ):
        raise ValueError(f"{reference} is neither callable nor an evaluator object")
    return cast(Callable[..., Any], evaluator)
