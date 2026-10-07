"""Prepare export filenames and import evaluators for the X-Ray application.

These services operate without Matplotlib widgets. Filename filtering keeps a variable name within
one path component.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable
from typing import Any, cast

import numpy as np

from designopt.core.arrays import as_integer_array

_INVALID_FILENAME_CHARACTERS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _record_index(value: int, size: int, *, name: str) -> int:
    """Validate one zero-based record index before controller state changes.

    Reject Boolean, noninteger, negative, and out-of-range inputs. Return a Python integer.
    Use the shared integer validator for the inclusive bounds check.
    Python permits negative indexing; this application requires an explicit configured index.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a zero-based integer")
    return int(as_integer_array(value, name=name, ndim=0, minimum=0, maximum=size - 1))


def _filename_component(name: str) -> str:
    """Return one portable filename part from a variable name.

    A filename part cannot contain a directory separator.

    Replace invalid path characters with underscores. Remove surrounding spaces and periods, then
    limit the name to 80 characters.
    If nothing remains, return ``"variable"``.
    """
    component = _INVALID_FILENAME_CHARACTERS.sub("_", name).strip(" .")
    return component[:80] or "variable"


def _import_evaluator(reference: str) -> Callable[..., Any]:
    """Import the evaluator identified by ``module:attribute``.

    Require a function, an object with a __call__ method, or an object with evaluate or response.
    These methods provide the accepted evaluator interface. Importing the module executes its
    Python code.
    Invalid references and missing attributes raise ValueError.

    A function or object that accepts function-call syntax is a callable. Objects provide that
    syntax through __call__.
    """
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
