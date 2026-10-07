"""Validate record indices, export filenames, and evaluator imports for the X-Ray application.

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

    Parameters
    ----------
    value : int
        Proposed zero-based record index. NumPy integer scalars are also accepted.
    size : int
        Number of configured records.
    name : str
        Parameter name used in validation errors.

    Returns
    -------
    int
        Index in the inclusive range zero through size minus one.

    Raises
    ------
    TypeError
        If value is Boolean or not an integer scalar.
    ValueError
        If value falls outside the configured records.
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

    Parameters
    ----------
    name : str
        Design-variable name used in one exported image filename.

    Returns
    -------
    str
        Filtered component of at most 80 characters, with no directory separators.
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

    Parameters
    ----------
    reference : str
        Importable module name and one attribute name separated by a colon.

    Returns
    -------
    callable or evaluator object
        Imported target accepted by the X-Ray evaluator interface.

    Raises
    ------
    ValueError
        If the reference is malformed, the attribute is missing, or the target lacks the interface.
    ImportError
        If the module cannot be imported. Other module-execution errors also propagate.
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
