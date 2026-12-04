# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that point option records and solver lookup apply the choice-name rule."""

from __future__ import annotations

import pytest

from designoptpy.point import LocalOptions, describe_solver
from designoptpy.point.adapters import ScipyMinimizeOptions


def test_option_records_store_the_canonical_choice_names() -> None:
    """Records accept case and separator variants of a choice and store the canonical name."""
    local = LocalOptions(first_derivative_stencil="Two_Point")  # type: ignore[arg-type]
    assert local.first_derivative_stencil == "two-point"
    assert "'two-point'" in repr(local)
    # "slsqp" has the same choice key as the canonical SciPy spelling "SLSQP".
    assert ScipyMinimizeOptions(method="slsqp").method == "SLSQP"
    assert describe_solver("Nelder_Mead").name == "nelder-mead"
    with pytest.raises(ValueError, match="'three-point', 'two-point'; got 'two point'"):
        LocalOptions(first_derivative_stencil="two point")  # type: ignore[arg-type]


def test_unknown_solver_name_lists_the_canonical_names() -> None:
    """An unknown solver name raises an error that lists the registered solver names."""
    # The choice-name rule trims and removes nothing, so "Nelder Mead" keeps its space.
    names = r"supported names are .*'nelder-mead'.*'levenberg-marquardt'"
    with pytest.raises(ValueError, match=names):
        describe_solver("Nelder Mead")
