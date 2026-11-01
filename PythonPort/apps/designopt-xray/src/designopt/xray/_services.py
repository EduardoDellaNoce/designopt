# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Validate record indices, export filenames, and evaluator imports for the X-Ray application.

These services operate without Matplotlib widgets. Filename filtering keeps a variable name within
one path component.
"""

from __future__ import annotations

import importlib
import re
from typing import cast

import numpy as np

from designopt.core import DesignEvaluator
from designopt.core.arrays import as_integer_array
from designopt.core.mapping import SystemFunction

_INVALID_FILENAME_CHARACTERS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _record_index(value: int, size: int, *, name: str) -> int:
    """Validate one zero-based record index before controller state changes.

    The function rejects Boolean, noninteger, negative, and out-of-range inputs and returns a
    Python integer. It uses the shared integer validator for the inclusive bounds check. Python
    permits negative indexing; this application requires an explicit configured index.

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

    The function replaces invalid path characters, including directory separators and control
    characters, with underscores. It removes surrounding spaces and periods, then limits the
    name to 80 characters. If nothing remains, it returns ``"variable"``. The result is one
    filename part, so it cannot select another folder.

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


def _import_evaluator(reference: str) -> DesignEvaluator | SystemFunction:
    """Import the evaluator identified by ``module:attribute``.

    A callable is a function or an object that accepts function-call syntax; objects provide that
    syntax through ``__call__``. The function requires a callable target, or an object that has an
    ``evaluate`` or ``response`` attribute. This check tests only that the attribute exists. A
    noncallable ``evaluate`` or ``response`` attribute fails later, when the domain calls it.
    Importing the module executes its Python code. Invalid references and missing attributes raise
    ValueError.

    Parameters
    ----------
    reference : str
        Importable module name and one attribute name separated by a colon.

    Returns
    -------
    callable or evaluator object
        Imported target that passed the check above.
        Import-time checks do not establish its numerical input/output contract.
        The domain checks that contract when it evaluates a design batch.

    Raises
    ------
    ValueError
        If the reference is malformed, the attribute is missing, or the target is not callable
        and has neither an ``evaluate`` nor a ``response`` attribute.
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
    return cast(DesignEvaluator | SystemFunction, evaluator)
