# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that construction and evaluation reject inputs that would silently change a result.

Each invalid input fails at the public boundary and names its parameter. Fractional or logical
indices could select another variable. Inconsistent facets could misclassify designs. An
unrepresentable state or a not-a-number (NaN) option could disable a numerical safeguard.
An option name that is not a string raises TypeError instead of an attribute error.
Valid archive members pass the same metadata check.
"""

from __future__ import annotations

from collections.abc import Callable
from zipfile import ZipInfo

import numpy as np
import pytest
from numpy.typing import ArrayLike

from designoptpy.core import InputLimits, requirement_space_labels
from designoptpy.core.geometry import Box, ConvexPolytope
from designoptpy.core.integrate import OdeResult, integrate_runge_kutta
from designoptpy.core.io import validate_archive_members
from designoptpy.core.mapping import ContinuousVariableMapping
from designoptpy.core.regions import region_limit_line_search
from designoptpy.core.sampling import HitAndRunOptions


@pytest.mark.parametrize("indices", [[0.9], [True], [2**64]])
def test_functional_setup_rejects_invalid_component_indices(
    indices: list[float | bool | int],
) -> None:
    """Check functional setup rejects invalid component indices.

    Parameters
    ----------
    indices : list[float | bool | int]
        Raw index values that must fail the stated integer-domain check.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Fractional, logical, and oversized component indices cannot select other variables.

    Regression: Functional indices must reject truncation, type confusion, and overflow.
    """
    with pytest.raises(ValueError, match="indices"):
        ContinuousVariableMapping.from_design_spaces(
            lambda _: 0, [[0], [1]], [[0], [2]], [1], component_indices=[indices]
        )


@pytest.mark.parametrize("bounds", [[[2], [1]], [[np.nan], [1]], [[0j], [1j]]])
def test_functional_setup_rejects_invalid_value_bounds(bounds: list[list[float | complex]]) -> None:
    """Check functional setup rejects invalid value bounds.

    Parameters
    ----------
    bounds : list[list[float | complex]]
        Invalid reversed, NaN, or complex functional-value bound matrix.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Functional value bounds are ordered, real, and free of NaN values.

    Regression: Functional value bounds must reject reversed, NaN, and complex inputs.
    """
    with pytest.raises(ValueError, match="functional_bounds"):
        ContinuousVariableMapping.from_design_spaces(lambda _: 0, [[0], [1]], bounds, [1])


@pytest.mark.parametrize(
    "facets,equations,parameter",
    [
        ([[0.5], [1]], [[-1, 0], [1, -1]], "facets"),
        ([[0], [2]], [[-1, 0], [1, -1]], "facets"),
        ([[0], [1]], [[np.nan, 0], [1, -1]], "equations"),
        ([[0], [1]], [[0, 0], [1, -1]], "equations"),
        ([[0], [1]], [[-1, 1], [1, -1]], "equations"),
        (np.empty((0, 1)), np.empty((0, 2)), "facets|equations"),
    ],
)
def test_direct_polytope_rejects_invalid_facets(
    facets: ArrayLike, equations: ArrayLike, parameter: str
) -> None:
    """Check direct polytope rejects invalid facets.

    Parameters
    ----------
    facets : ArrayLike
        Controlled invalid facet-index array for a one-dimensional polytope.
    equations : ArrayLike
        Controlled facet equations, including the stated inconsistent cases.
    parameter : str
        Expected parameter name or regular expression in the validation error.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Facet indices and supporting equations must agree before they can classify designs.

    Regression: Invalid facets and supporting equations must fail before classification.
    """
    with pytest.raises(ValueError, match=parameter):
        ConvexPolytope(np.array([[0.0], [1.0]]), facets, equations, 1)


@pytest.mark.parametrize(
    ("operation", "name"),
    [
        (
            lambda: requirement_space_labels(3, np.array([True]), np.array([True])),
            "requirement space",
        ),
        (
            lambda: integrate_runge_kutta(lambda x, _t: x, [0.0, 1.0], [1.0], method=None),
            "Runge-Kutta method",
        ),
        (
            lambda: region_limit_line_search(
                None, [[0.5]], [[1.0]], Box([0.0], [1.0]), first_search=None
            ),
            "first_search",
        ),
    ],
    ids=["requirement-space", "runge-kutta-method", "line-search-strategy"],
)
def test_option_names_that_are_not_strings_raise_type_error(
    operation: Callable[[], tuple[np.ndarray, np.ndarray | None] | OdeResult], name: str
) -> None:
    """Check option names that are not strings raise type error.

    Parameters
    ----------
    operation : Callable[[], tuple[numpy.ndarray, numpy.ndarray | None] | OdeResult]
        Selected operation or operation name that must raise the specified error.
    name : str
        Parameterized color, palette, or invalid option name for the selected case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A number or None cannot name an option, because only strings compare without case.

    Regression: Nonstring option selectors must raise named TypeError rather than attribute errors.
    """
    with pytest.raises(TypeError, match=name):
        operation()


def test_hit_and_run_rejects_nan_radius_factor() -> None:
    """Check hit and run rejects NaN radius factor.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A NaN radius update cannot disable adaptation validation.

    Regression: NaN radius-update factors must not bypass hit-and-run option validation.
    """
    with pytest.raises(ValueError, match="ball_walk_radius_update_factor"):
        HitAndRunOptions(ball_walk_radius_update_factor=np.nan)


def test_ode_rejects_overflow_in_requested_time_evolution() -> None:
    """Check ordinary differential equation rejects overflow in requested time evolution.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    An ordinary differential equation (ODE) solve rejects state overflow.

    A finite derivative can still produce an unrepresentable update over a long interval.

    Regression: State overflow must fail even when the differential-equation derivative is finite.
    """
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="ODE state"):
        integrate_runge_kutta(lambda x, t: [1e308], [0, 2], [0])


def test_archive_metadata_allows_empty_and_ordinary_members() -> None:
    """Check archive metadata allows empty and ordinary members.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Zero-byte entries and ordinary uncompressed data remain valid.

    Regression: Archive metadata validation must continue accepting empty and ordinary members.
    """
    member = ZipInfo("xl/workbook.xml")
    member.file_size = 20
    member.compress_size = 20
    validate_archive_members([ZipInfo("empty"), member], InputLimits())
