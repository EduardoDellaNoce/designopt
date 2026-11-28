# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that point option records and solver lookup apply the choice-name rule.

The rule of :mod:`designoptpy.core.choices` folds ASCII letter case and reads ``_`` as ``-``.
The records store the canonical name, so their representation never shows the caller's
spelling.
"""

from __future__ import annotations

import pytest

from designoptpy.point import LocalOptions, describe_solver
from designoptpy.point.adapters import ScipyMinimizeOptions


def test_option_records_store_the_canonical_choice_names() -> None:
    """Records keep the canonical spelling of a choice given in another spelling.

    No inputs.

    Returns
    -------
    None
        No value.

    Notes
    -----
    ``"Two_Point"`` has the choice key ``"two-point"``. The SciPy method ``"slsqp"`` has the
    key of the canonical SciPy spelling ``"SLSQP"``. The solver name ``"Nelder_Mead"`` has the
    key of the registered name ``"nelder-mead"``. A near miss lists the canonical names.

    Regression: A point option record rejected a case or separator variant, or stored the
    caller's spelling so that two equal settings printed differently.
    """
    local = LocalOptions(first_derivative_stencil="Two_Point")  # type: ignore[arg-type]
    assert local.first_derivative_stencil == "two-point"
    assert "'two-point'" in repr(local)
    assert ScipyMinimizeOptions(method="slsqp").method == "SLSQP"
    assert describe_solver("Nelder_Mead").name == "nelder-mead"
    with pytest.raises(ValueError, match="'three-point', 'two-point'; got 'two point'"):
        LocalOptions(first_derivative_stencil="two point")  # type: ignore[arg-type]


def test_unknown_solver_name_lists_the_canonical_names() -> None:
    """A solver name with a space names no solver, and the error lists the registered names.

    No inputs.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The rule trims and removes nothing, so ``"Nelder Mead"`` keeps its space and has no match.

    Regression: The registry lookup reported only the unknown name, so the caller had to read the
    documentation to find the valid names.
    """
    names = r"supported names are .*'nelder-mead'.*'levenberg-marquardt'"
    with pytest.raises(ValueError, match=names):
        describe_solver("Nelder Mead")
