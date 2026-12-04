# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Validate record indices, export filenames, and evaluator references for the X-Ray application.

These checks use no Qt widgets, so the controller can run them before any window state changes.
"""

from __future__ import annotations

import importlib
import re
from typing import cast

import numpy as np

from designoptpy.core import DesignEvaluator
from designoptpy.core.arrays import as_integer_array
from designoptpy.core.mapping import SystemFunction

_INVALID_FILENAME_CHARACTERS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _record_index(value: int, size: int, *, name: str) -> int:
    """Validate one zero-based record index.

    Python permits negative indices; this application requires an explicit index of a configured
    record.

    Parameters
    ----------
    value : int
        Proposed index. NumPy integer scalars are also accepted.
    size : int
        Number of configured records.
    name : str
        Parameter name used in error messages.

    Returns
    -------
    int
        Python integer in ``[0, size - 1]``.

    Raises
    ------
    TypeError
        If ``value`` is Boolean or not an integer scalar.
    ValueError
        If ``value`` is outside ``[0, size - 1]``.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a zero-based integer")
    return int(as_integer_array(value, name=name, ndim=0, minimum=0, maximum=size - 1))


def _filename_component(name: str) -> str:
    """Return one portable filename part from a variable name.

    Invalid path characters, directory separators included, and control characters become
    underscores. The result therefore cannot select another folder.

    Parameters
    ----------
    name : str
        Design-variable name used in one exported image filename.

    Returns
    -------
    str
        Name stripped of surrounding spaces and periods, then cut to at most 80 characters.
        ``"variable"`` when nothing remains.
    """
    component = _INVALID_FILENAME_CHARACTERS.sub("_", name).strip(" .")
    return component[:80] or "variable"


def _import_evaluator(reference: str) -> DesignEvaluator | SystemFunction:
    """Import the evaluator identified by ``module:attribute``.

    Importing the module executes its Python code. The target must be callable or have an
    ``evaluate`` or ``response`` attribute. The check tests only that the attribute exists, so a
    noncallable ``evaluate`` or ``response`` fails later, when the domain evaluates a design batch.
    The domain also checks the numerical input and output contract then.

    Parameters
    ----------
    reference : str
        Importable module name and one attribute name, separated by a colon.

    Returns
    -------
    DesignEvaluator or SystemFunction
        Imported target.

    Raises
    ------
    ValueError
        If the reference is malformed, the attribute is missing, or the target is not callable
        and has neither an ``evaluate`` nor a ``response`` attribute.
    ImportError
        If the module cannot be imported. Other errors of the module code also propagate.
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
